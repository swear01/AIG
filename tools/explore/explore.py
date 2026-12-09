#!/usr/bin/env python3
"""Let an LLM explore optimization flows on one graph, then replay and verify the best flow.

Steps: (1) run the resyn2 chain as the baseline, (2) start `claude -p` headless with the
aig MCP server as its only tools, (3) replay the best flow the explorer reached as a plain
`aig -f` script, time it warm, and (4) check equivalence with ABC `&cec`.

Example:
  tools/explore/explore.py --binary build/aig --graph ~/aig-bench-real/in/b19.aig --depth 138 \\
      --out ~/explore-runs --max-turns 30 --engine-budget-ms 20000
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import shutil
import socket
import subprocess
import tempfile
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from aigdriver import AigCrash, AigError, Session, flow_script, replay  # noqa: E402
from objective import describe, score  # noqa: E402

RESYN2 = ["balance", "rewrite", "refactor", "balance", "rewrite", "rewrite -z", "balance",
          "refactor -z", "rewrite -z", "balance"]
TOOL_NAMES = ["run", "status", "checkpoint", "restore", "discard", "show_flow", "write"]

SYSTEM = """You are optimizing an And-Inverter Graph with a GPU logic-synthesis engine, through tools.
Each `run` call executes engine commands (one pass each) on the current graph and reports ands/depth/time.
Commands (every command accepts --max-depth N, default = the engine cap; a pass never exceeds it):
- balance [-l]: rebuild AND trees for depth.
- rewrite [-z] [--rounds N]: 4-input cut rewriting with a precomputed library; -z accepts zero-gain moves (perturbs structure for later passes).
- rewrite -d [--relax L]: depth-oriented SOP balancing (like ABC &if -g); lowers depth, usually costs ANDs.
- refactor [-z] [-N 2..12]: cone collapse + ISOP factoring (default 10 leaves).
- resub [-K 4..12] [-N 0..2] [-F 0..9] [-z]: Boolean resubstitution with up to N new ANDs; -F adds observability don't-cares.
- fraig [-K K] [-N N] [-W W] [--rounds N]: merge proven functionally-equivalent nodes.
- resyn2rs [-F F]: the 18-pass resyn2rs script in one command.
Passes take ~1-500 ms. Lowering depth below the limit early can open room for area moves later,
because each pass may use slack up to --max-depth.
Only states within the objective's depth limit count; `run` marks a new best with *best* and the
best state is kept automatically as checkpoint `best`. Use checkpoint/restore to branch: try an idea, compare, go back. Batch several commands per `run` call to save turns.
Each `run` reply shows every command's change in ands/depth and its engine time, the budget left, and
how the best evolved over engine time; `status` also shows the checkpoint tree.
Be concise: no long reasoning in the text, just decide and act. The session runs until the engine
budget is spent: if you stop earlier while you are still finding new bests, you will be asked to
continue. When `run` says STOP, reply with a short summary: best ands/depth, the flow, and what you learned."""


def manifest_depth(graph_path: str) -> int | None:
    man = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(graph_path))), "MANIFEST.md")
    name = os.path.basename(graph_path)
    try:
        with open(man, encoding="utf-8") as f:
            lines = f.readlines()
        for line in lines:
            cells = [c.strip() for c in line.split("|")]
            if len(cells) > 6 and cells[1] + ".aig" == name:
                return int(cells[4])
    except (OSError, ValueError):
        pass
    return None


def warm_flow_ms(binary: str, graph: str, flow: list[str], lock: str | None) -> tuple[float, dict]:
    """Run the flow twice in one process; return the warm (second) total command time.

    GPU passes are not bit-reproducible, so a command with a tight --max-depth can fail on a
    rerun.  Like interactive mode, a failed command leaves the graph unchanged and the run
    continues; failures are counted in the result."""
    s = Session(binary, graph, depth_cap=None, lock_path=lock)
    try:
        for _ in range(2):
            s.restore("input") if "input" in s.checkpoints else s.checkpoint("input")
            s.engine_ms = 0.0
            errors = []
            for c in flow:
                r, _ = s.run(c)
                if not r.ok:
                    errors.append(f"{c}: {r.error}")
        return s.engine_ms, {"ands": s.stats.ands, "depth": s.stats.depth, "errors": errors}
    finally:
        s.close()


def abc_cec(orig: str, out: str, timeout_s: int = 1800) -> dict:
    abc = shutil.which("abc")
    if not abc:
        return {"cec": "skipped (no abc)"}
    t = time.perf_counter()
    try:
        p = subprocess.run([abc, "-q", f'&r "{orig}"; &cec "{out}"'], capture_output=True, text=True,
                           timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"cec": f"timeout after {timeout_s} s"}
    txt = (p.stdout + p.stderr).strip()
    # ABC exits 0 either way; trust only its verdict line, not paths echoed elsewhere.
    lines = [l.strip() for l in txt.splitlines()]
    if any(l.startswith("Networks are equivalent") for l in lines):
        verdict = "equivalent"
    elif any(l.startswith("Networks are NOT EQUIVALENT") or l.startswith("Networks are not equivalent")
             for l in lines):
        verdict = "NOT equivalent"
    else:
        verdict = "unknown"
    return {"cec": verdict, "cec_s": round(time.perf_counter() - t, 1), "cec_log": txt[-300:]}


def nudge(progress: dict, segments: list[dict], max_nudges: int) -> str | None:
    """The message that sends the LLM back to work after it ended a turn, or None to accept the stop.

    The stop is accepted once a budget is spent, once a continuation found no new best (the
    exploration converged), or after `max_nudges` continuations."""
    if progress.get("exhausted") or len(segments) > max_nudges:
        return None
    if len(segments) >= 2 and progress["improvements"] == segments[-2]["improvements"]:
        return None
    left_ms = max(0.0, progress["budget_ms"] - progress["engine_ms"])
    calls = "" if progress.get("max_calls") is None else f", {progress['max_calls'] - progress['calls']} tool calls"
    gained = progress["improvements"] - (segments[-2]["improvements"] if len(segments) >= 2 else 0)
    return (f"Not finished: {left_ms:.0f} of {progress['budget_ms']:.0f} ms engine budget "
            f"({100 * left_ms / max(progress['budget_ms'], 1e-9):.0f}%){calls} and "
            f"{progress['max_commands'] - progress['commands']} commands are left. "
            f"Best so far: ands={progress['best_ands']} depth={progress['best_depth']} "
            f"({gained} new bests since the {'start' if len(segments) < 2 else 'last continuation'}). "
            "Keep exploring until `run` says STOP: call status for the checkpoint tree, branch from a "
            "promising checkpoint, and try something you have not tried yet. "
            "The session ends early only when a whole continuation finds no new best.")


def request_best_write(sock_path: str | None, timeout_s: float = 900) -> str:
    """Ask the MCP server to write the exact best state now, while claude still lets it run."""
    if not sock_path or not os.path.exists(sock_path):
        return "no control socket"
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
            c.settimeout(timeout_s)
            c.connect(sock_path)
            c.sendall(b"write_best\n")
            with c.makefile("r", encoding="utf-8") as f:
                return f.readline().strip()
    except OSError as e:
        return f"error: {e}"


def run_claude(args, run_dir: str, cfg_path: str, prompt: str, sock_path: str | None = None) -> dict:
    """Run the LLM as one `claude -p` process fed through stream-json, so the MCP server (and the
    engine session) stays alive when we ask it to continue after it ended a turn."""
    mcp = {"mcpServers": {"aig": {"command": sys.executable, "args": [os.path.join(HERE, "mcp_server.py"), cfg_path]}}}
    mcp_path = os.path.join(run_dir, "mcp.json")
    with open(mcp_path, "w") as f:
        json.dump(mcp, f)
    argv = [args.claude, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            "--model", args.model, "--system-prompt", SYSTEM,
            "--tools", "", "--strict-mcp-config", "--mcp-config", mcp_path,
            "--allowedTools", ",".join(f"mcp__aig__{t}" for t in TOOL_NAMES),
            "--max-turns", str(args.max_turns),
            "--no-session-persistence", "--setting-sources", ""]
    if args.max_budget_usd:
        argv += ["--max-budget-usd", str(args.max_budget_usd)]
    progress_path = os.path.join(run_dir, "progress.json")
    t = time.perf_counter()
    p = subprocess.Popen(argv, cwd=run_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    timed_out = threading.Event()

    def on_timeout():
        timed_out.set()
        p.kill()

    timer = threading.Timer(args.llm_timeout_s, on_timeout)
    timer.start()
    stderr_tail = collections.deque(maxlen=20)  # bounded: claude may log a lot
    stderr_thread = threading.Thread(target=lambda: stderr_tail.extend(p.stderr), daemon=True)
    stderr_thread.start()

    def send(text):
        try:
            p.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n")
            p.stdin.flush()
        except OSError:  # claude exited; the stdout loop sees EOF and we report its exit code
            pass

    segments, messages, break_reply = [], [prompt], None
    try:
        send(prompt)
        for line in p.stdout:
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(m, dict) or m.get("type") != "result":
                continue
            try:
                with open(progress_path, encoding="utf-8") as f:
                    prog = json.load(f)
            except (OSError, json.JSONDecodeError):  # the LLM never called a tool
                prog = {"exhausted": True, "improvements": 0}
            segments.append({k: m.get(k) for k in ("num_turns", "total_cost_usd", "subtype", "is_error",
                                                   "result", "usage")}
                            | {"wall_s": round(time.perf_counter() - t, 1), **{k: prog.get(k) for k in (
                                "engine_ms", "commands", "calls", "improvements", "best_ands", "best_depth",
                                "exhausted")}})
            msg = None if m.get("is_error") and m.get("subtype") != "error_max_turns" else \
                nudge(prog, segments, args.max_nudges)
            if msg is None:
                break_reply = request_best_write(sock_path)
                break
            messages.append(msg)
            send(msg)
    finally:
        timer.cancel()  # the graceful shutdown below has its own timeout
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        stderr_thread.join(timeout=5)
    last = segments[-1] if segments else {}
    return {"llm_wall_s": round(time.perf_counter() - t, 1), "exit": p.returncode,
            "num_turns": sum(s.get("num_turns") or 0 for s in segments),
            "total_cost_usd": last.get("total_cost_usd"),  # claude reports the session total
            "nudges": len(messages) - 1, "segments": segments, "messages": messages,
            "best_write": break_reply,
            "subtype": last.get("subtype", "no_result"), "is_error": last.get("is_error", True),
            "result": last.get("result"), "timed_out": timed_out.is_set(),
            "stderr_tail": "".join(stderr_tail)[-2000:] if p.returncode else ""}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--graph", required=True, help="input AIGER path")
    ap.add_argument("--depth", type=int, help="engine cap D for every pass (default: MANIFEST.md next to the input dir)")
    ap.add_argument("--target-depth", default="resyn2",
                    help="objective depth limit: 'resyn2' (depth reached by the resyn2 chain), 'cap', or a number")
    ap.add_argument("--objective", choices=["ands", "adp"], default="ands")
    ap.add_argument("--out", required=True, help="root directory for run directories")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--claude", default="claude")
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--max-budget-usd", type=float)
    ap.add_argument("--engine-budget-ms", type=float, default=20000)
    ap.add_argument("--max-commands", type=int, default=150)
    ap.add_argument("--max-nudges", type=int, default=10,
                    help="times the runner may send the LLM back to work after it stops with budget left")
    ap.add_argument("--llm-timeout-s", type=int, default=3600)
    ap.add_argument("--lock", default="/tmp/aig-ge-gpu.lock")
    ap.add_argument("--no-cec", action="store_true")
    ap.add_argument("--keep-aig", action="store_true", help="keep the replayed output AIGER")
    ap.add_argument("--replay-attempts", type=int, default=5)
    ap.add_argument("--prompt-extra", default="", help="text appended to the user prompt")
    ap.add_argument("--flow", help="skip the LLM and use this flow file (one command per line); for testing")
    args = ap.parse_args()

    binary, graph = os.path.abspath(args.binary), os.path.abspath(os.path.expanduser(args.graph))
    D = args.depth or manifest_depth(graph)
    if D is None:
        sys.exit("pass --depth (no MANIFEST.md entry)")
    name = os.path.basename(graph).removesuffix(".aig")
    run_dir = os.path.join(os.path.abspath(os.path.expanduser(args.out)), f"{name}-{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(run_dir)
    summary = {"graph": name, "depth_cap": D, "objective": args.objective, "model": args.model,
               "max_turns": args.max_turns, "engine_budget_ms": args.engine_budget_ms}

    base_flow = [f"{c} --max-depth {D}" for c in RESYN2]
    base_ms, base = warm_flow_ms(binary, graph, base_flow, args.lock)
    summary["resyn2"] = {**base, "warm_ms": round(base_ms, 1)}
    print(f"[{name}] resyn2 chain: {base} {base_ms:.1f} ms", flush=True)
    T = {"resyn2": base["depth"], "cap": D}.get(args.target_depth)
    if T is None:
        T = int(args.target_depth)
    summary["depth_limit"] = T

    cfg = {"binary": binary, "graph": graph, "depth_cap": D, "depth_limit": T, "objective": args.objective,
           "max_tool_calls": max(1, args.max_turns - 2),
           "engine_budget_ms": args.engine_budget_ms, "max_commands": args.max_commands,
           "lock_path": args.lock, "run_dir": run_dir, "write_best": True,
           "control_socket": None}
    cfg_path = os.path.join(run_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)

    if args.flow:
        with open(args.flow, encoding="utf-8") as f:
            flow = [l.strip() for l in f if l.strip() and not l.startswith("#")]
        best = {"flow": flow}
    else:
        in_stats = _input_stats(binary, graph)
        prompt = (f"Graph {name}: {in_stats['ands']} ANDs, depth {in_stats['depth']}. "
                  f"Objective: {describe(args.objective, T)} (passes may use depth up to {D} on the way). "
                  f"Baseline to beat (resyn2: {', '.join(RESYN2)}): ands={base['ands']} depth={base['depth']} "
                  f"in {base_ms:.0f} ms. Engine budget {args.engine_budget_ms:.0f} ms, "
                  f"{args.max_turns} turns. Use the budget: keep exploring until STOP or few tool calls are left. "
                  f"{args.prompt_extra} Start.")
        summary["prompt"] = prompt
        # unix socket paths are limited to ~100 bytes, so not under run_dir
        sock_dir = tempfile.mkdtemp(prefix="aigx-")
        try:
            cfg["control_socket"] = os.path.join(sock_dir, "ctl.sock")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=1)
            llm = run_claude(args, run_dir, cfg_path, prompt, cfg["control_socket"])
        finally:
            shutil.rmtree(sock_dir, ignore_errors=True)
        with open(os.path.join(run_dir, "llm.json"), "w") as f:
            json.dump(llm, f, indent=1)
        summary["llm"] = {k: llm.get(k) for k in ("llm_wall_s", "num_turns", "total_cost_usd", "nudges",
                                                  "best_write", "timed_out", "subtype", "is_error", "exit", "result")}
        if llm.get("timed_out") or llm.get("subtype") == "no_result":
            print(f"[{name}] warning: the LLM session ended abnormally: {summary['llm']}", file=sys.stderr)
        if not os.path.exists(os.path.join(run_dir, "best.json")):  # no tool call ever started the engine
            summary["llm"]["stderr_tail"] = llm.get("stderr_tail")
            with open(os.path.join(run_dir, "summary.json"), "w") as f:
                json.dump(summary, f, indent=1)
            sys.exit(f"[{name}] the LLM made no tool call (exit {llm.get('exit')}); see summary.json")
        with open(os.path.join(run_dir, "best.json"), encoding="utf-8") as f:
            best = json.load(f)
        summary["explore"] = {k: best.get(k) for k in ("ands", "depth", "engine_ms", "commands",
                                                       "peak_checkpoint_bytes", "graph_bytes")}
        flow = best["flow"]

    out_aig = os.path.join(run_dir, "best.aig")
    with open(os.path.join(run_dir, "best_flow.aigs"), "w") as f:
        f.write("\n".join(flow) + "\n")
    with open(os.path.join(run_dir, "replay.aigs"), "w") as f:
        f.write(flow_script(graph, flow, out_aig))
    # GPU passes are not bit-reproducible: a command with a tight --max-depth can fail on a
    # rerun, and aig -f stops at the first error.  Retry a few times and report the attempts.
    failures, rep = [], None
    for _ in range(args.replay_attempts):
        try:
            rep = replay(binary, graph, flow, out_aig, args.lock, workdir=run_dir)
            break
        except (AigError, AigCrash) as e:
            failures.append(str(e)[-300:])
    base_score = score(args.objective, base["ands"], base["depth"], T)
    final = {"source": None, "score": math.inf, "depth": math.inf}
    if rep is None:
        summary["replay_failed"] = failures
    else:
        summary["replay"] = {"ands": rep["ands"], "depth": rep["depth"], "cold_wall_s": rep["wall_s"],
                             "failed_attempts": failures}
        warm_ms, warm = warm_flow_ms(binary, graph, flow, args.lock) if flow else (0.0, {"errors": []})
        summary["replay"]["warm_ms"] = round(warm_ms, 1)
        summary["replay"]["warm_errors"] = warm["errors"]
        summary["replay"]["score"] = score(args.objective, rep["ands"], rep["depth"], T)
        summary["replay"]["beats_resyn2"] = summary["replay"]["score"] < base_score
        final = {"source": "replay", "path": out_aig, "ands": rep["ands"], "depth": rep["depth"],
                 "score": summary["replay"]["score"]}
    # The result is the better of the exact best state the explorer kept (best_state.aig, written
    # by the MCP server) and the replay of its flow: GPU passes are not bit-reproducible, so the
    # replay can land elsewhere, even past the depth limit.
    state_aig = os.path.join(run_dir, "best_state.aig")
    if os.path.exists(state_aig) and not args.flow:
        try:
            st = _input_stats(binary, state_aig)
        except (AigError, AigCrash) as e:  # fall back to the replay
            summary["explored_state_failed"] = str(e)[-300:]
        else:
            sc = score(args.objective, st["ands"], st["depth"], T)
            summary["explored_state"] = {**st, "score": sc}
            if sc < final["score"] or (sc == final["score"] and st["depth"] < final["depth"]):
                final = {"source": "explored_state", "path": state_aig, **st, "score": sc}
    if final["source"] is None:
        with open(os.path.join(run_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        sys.exit(f"[{name}] replay failed {len(failures)} times and no explored state: {failures[-1] if failures else 'no attempts'}")
    final["beats_resyn2"] = final["score"] < base_score
    if not args.no_cec and flow:
        final.update(abc_cec(graph, final["path"]))
    for path in (out_aig, state_aig):
        if not args.keep_aig and os.path.exists(path):
            os.remove(path)
    if not args.keep_aig:
        final.pop("path", None)  # deleted
    summary["final"] = final
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in summary if k not in ("prompt",)}, indent=1))


def _input_stats(binary: str, graph: str) -> dict:
    s = Session(binary, graph, lock_path=None, backend="")
    try:
        return {"ands": s.stats.ands, "depth": s.stats.depth}
    finally:
        s.close()


if __name__ == "__main__":
    main()
