#!/usr/bin/env python3
"""MCP stdio server that exposes one `aig` session as tools.

Usage: mcp_server.py RUN_CONFIG.json

The config names the binary, graph, depth limit, objective, budgets and the
run directory (trace.jsonl and best.json go there).  The protocol is plain
newline-delimited JSON-RPC 2.0 as in the MCP stdio transport; no SDK needed.
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import socket
import sys
import threading
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aigdriver import _NAME, AigCrash, AigError, Session  # noqa: E402
from objective import describe, score  # noqa: E402

PROTOCOL = "2025-06-18"
BEST = "best"  # checkpoint the explorer keeps on the best state
_CURRENT = "_current"  # scratch checkpoint while writing the best state mid-session
RESERVED = (BEST, "input", _CURRENT)
BEST_FILE = "best_state"  # best export `best_state.aig`; the `write` tool may not use this name
# JSON Schema patterns search, so they are anchored; re.fullmatch accepts them as they are.
WRITE_NAME = r"^[A-Za-z0-9_\-]{1,32}$"
CP_NAME = f"^{_NAME.pattern}$"

TOOLS = [
    {"name": "run",
     "description": ("Run optimization commands in order on the current graph, stopping at the first error. "
                     "Each line is one engine command, e.g. 'rewrite -z', 'resub -K 8 -N 2', 'fraig', 'rewrite -d'. "
                     "--max-depth defaults to the depth limit; pass a smaller one to tighten it. "
                     "Returns ands/depth with the change against the previous state and the engine ms of each "
                     "command, then the best state, the remaining budget and progress."),
     "inputSchema": {"type": "object", "properties": {
         "commands": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 20}},
         "required": ["commands"]}},
    {"name": "status",
     "description": ("Current ands/depth, flow length, best state so far, remaining budget, progress of the best "
                     "over engine time, and the checkpoint tree (each checkpoint with its parent, ands/depth, "
                     "commands since the parent and memory)."),
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "checkpoint",
     "description": ("Save the current graph under NAME (overwrites an existing NAME). The engine stores each "
                     "version as a delta from its neighbour or as a full copy. Replies with the checkpoint tree and memory. "
                     "'best' is kept up to date automatically; 'best', 'input' and '_current' are reserved."),
     "inputSchema": {"type": "object", "properties": {"name": {"type": "string", "pattern": CP_NAME}}, "required": ["name"]}},
    {"name": "restore",
     "description": ("Return to a saved checkpoint; the checkpoint stays. 'input' is the original graph, "
                     "'best' the best state so far. Free (no engine budget)."),
     "inputSchema": {"type": "object", "properties": {"name": {"type": "string", "pattern": CP_NAME}}, "required": ["name"]}},
    {"name": "discard",
     "description": "Delete a checkpoint you no longer need, to free its memory.",
     "inputSchema": {"type": "object", "properties": {"name": {"type": "string", "pattern": CP_NAME}},
                     "required": ["name"]}},
    {"name": "show_flow",
     "description": "Print the command list that produced the current graph (or the best graph with which='best').",
     "inputSchema": {"type": "object", "properties": {"which": {"type": "string", "enum": ["current", "best"]}}}},
    {"name": "write",
     "description": ("Write the current graph as AIGER to the run directory as NAME.aig "
                     f"(NAME 1-32 chars of [A-Za-z0-9_-]; '{BEST_FILE}' is reserved)."),
     "inputSchema": {"type": "object", "properties": {"name": {"type": "string", "pattern": WRITE_NAME}},
                     "required": ["name"]}},
]


def check_args(tool: dict, args) -> None:
    """Validate `args` against the tool's inputSchema (the subset used here); raise ValueError."""
    schema = tool["inputSchema"]
    props = schema["properties"]
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    for k in args:
        if k not in props:
            raise ValueError(f"unknown argument {k!r}; allowed: {sorted(props)}")
    for k in schema.get("required", []):
        if k not in args:
            raise ValueError(f"missing argument {k!r}")
    for k, v in args.items():
        sp = props[k]
        kind = sp["type"]
        if kind == "string":
            if not isinstance(v, str):
                raise ValueError(f"{k} must be a string")
            if "enum" in sp and v not in sp["enum"]:
                raise ValueError(f"{k} must be one of {sp['enum']}")
            if "pattern" in sp and not re.fullmatch(sp["pattern"], v):
                raise ValueError(f"{k} {v!r} must match [{sp['pattern']}]")
        elif kind == "array":
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise ValueError(f"{k} must be an array of strings")
            if len(v) < sp.get("minItems", 0) or len(v) > sp.get("maxItems", len(v)):
                raise ValueError(f"{k} needs {sp.get('minItems', 0)}-{sp.get('maxItems', 'any')} items, got {len(v)}")


class Explorer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.run_dir = cfg["run_dir"]
        os.makedirs(self.run_dir, exist_ok=True)
        self.objective = cfg.get("objective", "ands")
        self.depth_limit = cfg.get("depth_limit")
        self.budget_ms = float(cfg.get("engine_budget_ms", 30000))
        self.max_commands = int(cfg.get("max_commands", 200))
        self.max_calls = cfg.get("max_tool_calls")
        self.n_commands = 0
        self.n_calls = 0
        self.improvements = []  # (command index, engine ms, ands, depth) for every new best
        self.best_written = -1  # len(improvements) when best_state.aig was last written
        self.sess = Session(cfg["binary"], cfg["graph"], depth_cap=cfg.get("depth_cap", self.depth_limit),
                            trace_path=os.path.join(self.run_dir, "trace.jsonl"),
                            lock_path=cfg.get("lock_path", "/tmp/aig-ge-gpu.lock"),
                            timeout_s=float(cfg.get("command_timeout_s", 180)))
        self.sess.checkpoint("input")
        st = self.sess.stats
        self.best = {"ands": st.ands, "depth": st.depth, "flow": [], "score": self._score(st.ands, st.depth)}
        if not math.isinf(self.best["score"]):  # a feasible input is the first best
            self.sess.checkpoint(BEST)
        self.best_sig = None  # (mtime_ns, size) of best_state.aig as this explorer wrote it
        self._save_best()
        self._save_progress()

    def _score(self, ands, depth):
        return score(self.objective, ands, depth, self.depth_limit)

    def _save_best(self):
        b = dict(self.best)
        b["score"] = None if math.isinf(b["score"]) else b["score"]
        path = os.path.join(self.run_dir, "best.json")
        with open(path + ".tmp", "w") as f:  # atomic: the runner may read it while we write
            json.dump({**b, "engine_ms": round(self.sess.engine_ms, 3), "commands": self.n_commands,
                       "peak_checkpoint_bytes": self.sess.peak_checkpoint_bytes,
                       "graph_bytes": self.sess.usage.graph_bytes if self.sess.usage else None}, f, indent=1)
        os.replace(path + ".tmp", path)

    def exhausted(self) -> bool:
        """True once `run` would answer STOP to the next command."""
        return (self.sess.engine_ms >= self.budget_ms or self.n_commands >= self.max_commands
                or (self.max_calls is not None and self.n_calls >= self.max_calls))

    def _budget_line(self):
        calls = "" if self.max_calls is None else f", {max(0, self.max_calls - self.n_calls)} tool calls left"
        used = self.sess.engine_ms
        return (f"budget: {max(0.0, self.budget_ms - used):.0f} of {self.budget_ms:.0f} ms engine left "
                f"({100 * used / max(self.budget_ms, 1e-9):.0f}% used), "
                f"{max(0, self.max_commands - self.n_commands)} commands{calls} left")

    def _progress_line(self):
        """The best AND count sampled at each quarter of the engine time used so far, and the last gain."""
        used = self.sess.engine_ms
        if not self.improvements:
            return "progress: no state has beaten the input yet"
        pts = []
        for q in (0.25, 0.5, 0.75, 1.0):
            t = used * q
            before = [i for i in self.improvements if i[1] <= t]
            pts.append(f"{t / 1000:.1f}s {before[-1][2] if before else self.sess.input_stats.ands}")
        k, t_ms, _, _ = self.improvements[-1]
        return (f"progress: best ands over engine time: {' -> '.join(pts)}; last new best "
                f"{self.n_commands - k} commands and {(used - t_ms) / 1000:.1f}s of engine time ago")

    def _tree_lines(self):
        """Checkpoints as a tree.  A checkpoint's parent is the deepest earlier one (by flow length, then
        creation order) whose flow is a prefix of its own; the current graph hangs under the deepest of all."""
        cps = self.sess.checkpoints
        u = self.sess.usage
        order = sorted(cps, key=lambda n: len(cps[n].flow))  # stable: creation order among equal lengths

        def under(flow, among):
            return next((n for n in reversed(among) if flow[:len(cps[n].flow)] == cps[n].flow), None)

        kids = {}
        for i, n in enumerate(order):
            kids.setdefault(under(cps[n].flow, order[:i]), []).append(n)
        out = ["checkpoint tree (ands/depth, +commands from parent, memory):"]

        def walk(n, ind, base):
            c = cps[n]
            mb = u.names.get(n, (0, "?"))[0] / 1e6 if u else 0.0
            out.append(f"{'  ' * ind}{n}: {c.stats.ands}/{c.stats.depth} +{len(c.flow) - base} cmds, {mb:.2f} MB")
            for k in kids.get(n, []):
                walk(k, ind + 1, len(c.flow))

        for root in kids.get(None, []):
            walk(root, 1, 0)
        at = under(self.sess.flow, order)
        here = f"+{len(self.sess.flow) - len(cps[at].flow)} cmds after {at}" if at else "not under any checkpoint"
        out.append(f"  current: {self.sess.stats.short()}, {here}")
        return out

    def _save_progress(self):
        """State for the runner, which decides whether to ask the LLM to continue."""
        path = os.path.join(self.run_dir, "progress.json")
        b = self.best
        with open(path + ".tmp", "w") as f:
            json.dump({"engine_ms": round(self.sess.engine_ms, 3), "budget_ms": self.budget_ms,
                       "commands": self.n_commands, "max_commands": self.max_commands,
                       "calls": self.n_calls, "max_calls": self.max_calls, "exhausted": self.exhausted(),
                       "best_ands": b["ands"], "best_depth": b["depth"],
                       "best_score": None if math.isinf(b["score"]) else b["score"],
                       "improvements": len(self.improvements)}, f)
        os.replace(path + ".tmp", path)

    def _best_line(self):
        b = self.best
        return f"best: ands={b['ands']} depth={b['depth']} ({len(b['flow'])} cmds)"

    # -- tools -------------------------------------------------------------
    def _note_best(self, st) -> str:
        """Make the current graph the best if it beats it; returns the mark for the reply line."""
        s = self._score(st.ands, st.depth)
        if math.isinf(s) or not (s < self.best["score"] or (s == self.best["score"] and st.depth < self.best["depth"])):
            return ""
        self.sess.checkpoint(BEST)  # the result is this exact graph, not a replay of its flow
        self.best = {"ands": st.ands, "depth": st.depth, "flow": list(self.sess.flow), "score": s}
        self.improvements.append((self.n_commands, self.sess.engine_ms, st.ands, st.depth))
        self._save_best()
        return " *best*"

    def run(self, commands):
        out = []
        failed = False
        for c in commands:
            if (self.sess.engine_ms >= self.budget_ms or self.n_commands >= self.max_commands
                    or (self.max_calls is not None and self.n_calls > self.max_calls)):
                out.append("STOP: budget exhausted; finish and summarize.")
                break
            self.n_commands += 1
            prev = self.sess.stats
            try:
                r, st = self.sess.run(c)
            except ValueError as e:
                out.append(f"{c} -> rejected: {e}")
                failed = True
                break
            ms = st.last_ms
            if not r.ok:
                failed = True
                if r.committed:  # a composite command failed after some steps committed
                    mark = self._note_best(st)
                    out.append(f"{c} -> error: {r.error}; {len(r.committed)} step(s) committed before it "
                               f"({'; '.join(r.committed)}), graph CHANGED: ands={st.ands} ({st.ands - prev.ands:+d}) "
                               f"depth={st.depth} ({st.depth - prev.depth:+d}){mark}")
                elif self.sess.stats is not prev:  # changed without naming its steps
                    mark = self._note_best(st)
                    out.append(f"{c} -> error: {r.error} (finished steps kept: {st.short()}){mark}")
                else:
                    out.append(f"{c} -> error: {r.error} (graph unchanged: {st.short()})")
                break
            mark = self._note_best(st)
            out.append(f"{c} -> ands={st.ands} ({st.ands - prev.ands:+d}) depth={st.depth} "
                       f"({st.depth - prev.depth:+d}) {ms:.1f}ms{mark}")
        out += [self._best_line(), self._budget_line(), self._progress_line()]
        if failed:
            return "\n".join(out), True
        return "\n".join(out)

    def status(self):
        st = self.sess.stats
        u = self.sess.checkpoint_usage()
        return "\n".join([f"current: {st.short()} flow={len(self.sess.flow)} cmds", self._best_line(),
                          self._budget_line(), self._progress_line(), *self._tree_lines(), u.short()])

    def checkpoint(self, name):
        if name in RESERVED:
            raise ValueError(f"'{name}' is kept by the explorer; pick another name")
        cp = self.sess.checkpoint(name)
        return "\n".join([f"saved {name}: {cp.stats.short()}", *self._tree_lines(), self.sess.usage.short()])

    def restore(self, name):
        st = self.sess.restore(name)
        return "\n".join([f"restored {name}: {st.short()} flow={len(self.sess.flow)} cmds", *self._tree_lines(),
                          self.sess.usage.short()])

    def discard(self, name):
        if name in RESERVED:
            raise ValueError(f"'{name}' cannot be discarded")
        self.sess.discard(name)
        return f"discarded {name}\n{self.sess.usage.short()}"

    def show_flow(self, which="current"):
        flow = self.best["flow"] if which == "best" else self.sess.flow
        return "\n".join(flow) if flow else "(empty: the input graph)"

    def write(self, name):
        if not re.fullmatch(WRITE_NAME, name):
            raise ValueError("name must be 1-32 chars of [A-Za-z0-9_-]")
        if name == BEST_FILE:
            raise ValueError(f"'{name}' is the best export; pick another name")
        path = os.path.join(self.run_dir, name + ".aig")
        self.sess.write(path)
        return f"wrote {path}"

    def call(self, name, args):
        fn = {"run": self.run, "status": self.status, "checkpoint": self.checkpoint, "restore": self.restore,
              "discard": self.discard, "show_flow": self.show_flow, "write": self.write}.get(name)
        if fn is None:
            raise ValueError(f"unknown tool {name}")
        self.n_calls += 1
        try:
            check_args(next(t for t in TOOLS if t["name"] == name), args)
            res = fn(**args)
            return res if isinstance(res, tuple) else (res, False)
        finally:
            self._save_progress()

    @staticmethod
    def _sig(path):
        """File identity for the export cache: a changed or missing file is rewritten."""
        try:
            st = os.stat(path)
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def write_best(self, keep_current: bool = True) -> str | None:
        """Write the best state, exactly as explored, to best_state.aig (once per best).

        With keep_current the session returns to the graph it was on, so a request that arrives
        mid-session does not move the LLM's current graph."""
        if not self.cfg.get("write_best") or BEST not in self.sess.checkpoints:
            return None
        path = os.path.join(self.run_dir, BEST_FILE + ".aig")
        if self.best_written != len(self.improvements) or self._sig(path) != self.best_sig:
            if keep_current:
                self.sess.checkpoint(_CURRENT)
            try:
                self.sess.restore(BEST)
                self.sess.write(path + ".tmp.aig")
                os.replace(path + ".tmp.aig", path)
                self.best_sig = self._sig(path)
                self.best_written = len(self.improvements)
            finally:
                if keep_current:
                    try:
                        self.sess.restore(_CURRENT)
                    finally:
                        self.sess.discard(_CURRENT)
        return path

    def close(self):
        try:
            self._save_best()
            self._save_progress()
            # Fallback only: claude kills its MCP servers about a second after asking them to stop,
            # too soon to write a large graph.  The runner asks for the write over the control socket.
            self.write_best(keep_current=False)
        except Exception as e:  # e.g. the engine crashed; do not mask the original error
            sys.stderr.write(f"close: {type(e).__name__}: {e}\n")
        finally:
            self.sess.close()


def respond(msg_id, result=None, error=None):
    m = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        m["error"] = error
    else:
        m["result"] = result
    sys.stdout.write(json.dumps(m) + "\n")
    sys.stdout.flush()


LOCK = threading.Lock()  # one engine user at a time: tool calls and control requests
HOLDER: dict = {}  # "ex": the Explorer once started


def control_server(path: str):
    """Answer `write_best` requests from the runner on a unix socket, one line per request.

    The runner asks before it ends the LLM process, while this server still has time to write.
    A broken connection ends only that connection, not the server."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
        srv.bind(path)
        srv.listen(1)
        while True:
            conn, _ = srv.accept()
            try:
                with conn, conn.makefile("rw", encoding="utf-8") as f:
                    for line in f:
                        try:
                            if line.strip() != "write_best":
                                raise ValueError(f"unknown request {line.strip()!r}")
                            with LOCK:
                                ex = HOLDER.get("ex")
                                out = ex.write_best() if ex else None
                            reply = f"ok {out or ''}"
                        except Exception as e:
                            reply = f"error: {type(e).__name__}: {e}"
                        f.write(reply + "\n")
                        f.flush()
            except OSError:  # the runner went away mid-request
                pass


def _exit_on_signal(signum, _frame):
    raise SystemExit(128 + signum)  # run the `finally` cleanup (best.json, the aig process)


def main():
    signal.signal(signal.SIGTERM, _exit_on_signal)
    signal.signal(signal.SIGHUP, _exit_on_signal)
    if len(sys.argv) != 2:
        sys.exit("usage: mcp_server.py RUN_CONFIG.json")
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    with open(sys.argv[1], encoding="utf-8") as f:
        cfg = json.load(f)
    ex = None  # started on the first tool call, so `initialize` answers at once
    if cfg.get("control_socket"):
        threading.Thread(target=control_server, args=(cfg["control_socket"],), daemon=True).start()
    instructions = f"Objective: {describe(cfg.get('objective', 'ands'), cfg.get('depth_limit'))}."
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                respond(None, error={"code": -32700, "message": "parse error"})
                continue
            if not isinstance(msg, dict):
                respond(None, error={"code": -32600, "message": "invalid request: not an object"})
                continue
            mid, method = msg.get("id"), msg.get("method")
            if mid is None:  # notification
                continue
            if isinstance(mid, bool) or not isinstance(mid, (int, str)) or not isinstance(method, str):
                respond(mid if isinstance(mid, (int, str)) and not isinstance(mid, bool) else None,
                        error={"code": -32600, "message": "invalid request: bad id or method"})
                continue
            params = msg.get("params", {})
            if method in ("initialize", "tools/call") and (
                    not isinstance(params, dict) or (method == "tools/call" and not isinstance(params.get("name"), str))):
                respond(mid, error={"code": -32602, "message": "invalid params"})
                continue
            if method == "initialize":
                version = params.get("protocolVersion", PROTOCOL)
                respond(mid, {"protocolVersion": version if isinstance(version, str) else PROTOCOL,
                              "capabilities": {"tools": {}},
                              "serverInfo": {"name": "aig-explore", "version": "0.1"},
                              "instructions": instructions})
            elif method == "tools/list":
                respond(mid, {"tools": TOOLS})
            elif method == "tools/call":
                p = params
                try:
                    with LOCK:
                        if ex is None:
                            ex = HOLDER["ex"] = Explorer(cfg)
                        args = p.get("arguments")
                        text, is_err = ex.call(p["name"], {} if args is None else args)
                except (ValueError, TypeError, AigError) as e:
                    text, is_err = f"error: {e}", True
                except AigCrash as e:
                    text, is_err = f"engine crashed: {e}. The session is over; summarize.", True
                except Exception as e:  # keep the server alive; the trace has the details
                    traceback.print_exc(file=sys.stderr)
                    text, is_err = f"internal error: {type(e).__name__}: {e}", True
                respond(mid, {"content": [{"type": "text", "text": text}], "isError": is_err})
            elif method == "ping":
                respond(mid, {})
            else:
                respond(mid, error={"code": -32601, "message": f"method not found: {method}"})
    except Exception:
        traceback.print_exc(file=sys.stderr)
    finally:
        if ex is not None:
            with LOCK:
                try:
                    ex.close()
                finally:
                    HOLDER["ex"] = None  # no control request on a closed session


if __name__ == "__main__":
    main()
