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
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aigdriver import AigCrash, AigError, Session  # noqa: E402
from objective import describe, score  # noqa: E402

PROTOCOL = "2025-06-18"

TOOLS = [
    {"name": "run",
     "description": ("Run optimization commands in order on the current graph, stopping at the first error. "
                     "Each line is one engine command, e.g. 'rewrite -z', 'resub -K 8 -N 2', 'fraig', 'rewrite -d'. "
                     "--max-depth defaults to the depth limit; pass a smaller one to tighten it. "
                     "Returns ands/depth/ms after each command."),
     "inputSchema": {"type": "object", "properties": {
         "commands": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 20}},
         "required": ["commands"]}},
    {"name": "status",
     "description": ("Current ands/depth, flow length, best state so far, remaining budget, and each checkpoint "
                     "with the memory it uses."),
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "checkpoint",
     "description": ("Save the current graph under NAME (overwrites an existing NAME). Cheap: the engine keeps "
                     "deltas between versions, not graph copies. Replies with the checkpoint memory in use."),
     "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "restore",
     "description": ("Return to a saved checkpoint; the checkpoint stays. 'input' is the original graph. "
                     "Free (no engine budget)."),
     "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "discard",
     "description": "Delete a checkpoint you no longer need, to free its memory.",
     "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "show_flow",
     "description": "Print the command list that produced the current graph (or the best graph with which='best').",
     "inputSchema": {"type": "object", "properties": {"which": {"type": "string", "enum": ["current", "best"]}}}},
    {"name": "write",
     "description": "Write the current graph as AIGER to the run directory as NAME.aig.",
     "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
]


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
        self.sess = Session(cfg["binary"], cfg["graph"], depth_cap=cfg.get("depth_cap", self.depth_limit),
                            trace_path=os.path.join(self.run_dir, "trace.jsonl"),
                            lock_path=cfg.get("lock_path", "/tmp/aig-ge-gpu.lock"),
                            backend=cfg.get("backend", "gpu"), timeout_s=float(cfg.get("command_timeout_s", 180)))
        self.sess.checkpoint("input")
        st = self.sess.stats
        self.best = {"ands": st.ands, "depth": st.depth, "flow": [], "score": self._score(st.ands, st.depth)}
        self._save_best()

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

    def _budget_line(self):
        calls = "" if self.max_calls is None else f", {max(0, self.max_calls - self.n_calls)} tool calls left"
        return (f"budget: {max(0.0, self.budget_ms - self.sess.engine_ms):.0f} ms engine, "
                f"{self.max_commands - self.n_commands} commands{calls} left")

    def _best_line(self):
        b = self.best
        return f"best: ands={b['ands']} depth={b['depth']} ({len(b['flow'])} cmds)"

    # -- tools -------------------------------------------------------------
    def run(self, commands):
        out = []
        for c in commands:
            if (self.sess.engine_ms >= self.budget_ms or self.n_commands >= self.max_commands
                    or (self.max_calls is not None and self.n_calls > self.max_calls)):
                out.append("STOP: budget exhausted; finish and summarize.")
                break
            self.n_commands += 1
            try:
                r, st = self.sess.run(c)
            except ValueError as e:
                out.append(f"{c} -> rejected: {e}")
                break
            ms = st.last_ms
            if not r.ok:
                out.append(f"{c} -> error: {r.error} (graph unchanged: {st.short()})")
                break
            mark = ""
            s = self._score(st.ands, st.depth)
            if s < self.best["score"] or (s == self.best["score"] and st.depth < self.best["depth"]):
                self.best = {"ands": st.ands, "depth": st.depth, "flow": list(self.sess.flow), "score": s}
                self._save_best()
                mark = " *best*"
            out.append(f"{c} -> {st.short()} {ms:.1f}ms{mark}")
        out += [self._best_line(), self._budget_line()]
        return "\n".join(out)

    def status(self):
        st = self.sess.stats
        u = self.sess.checkpoint_usage()
        cps = ", ".join(f"{n}({c.stats.ands}/{c.stats.depth}, {u.names.get(n, (0, '?'))[0] / 1e6:.2f} MB)"
                        for n, c in self.sess.checkpoints.items())
        return "\n".join([f"current: {st.short()} flow={len(self.sess.flow)} cmds", self._best_line(),
                          self._budget_line(), f"checkpoints: {cps}", u.short()])

    def checkpoint(self, name):
        cp = self.sess.checkpoint(name)
        return f"saved {name}: {cp.stats.short()}\n{self.sess.usage.short()}"

    def restore(self, name):
        st = self.sess.restore(name)
        return f"restored {name}: {st.short()} flow={len(self.sess.flow)} cmds\n{self.sess.usage.short()}"

    def discard(self, name):
        if name == "input":
            return "error: 'input' cannot be discarded"
        self.sess.discard(name)
        return f"discarded {name}\n{self.sess.usage.short()}"

    def show_flow(self, which="current"):
        flow = self.best["flow"] if which == "best" else self.sess.flow
        return "\n".join(flow) if flow else "(empty: the input graph)"

    def write(self, name):
        if not re.fullmatch(r"[A-Za-z0-9_\-]{1,32}", name):
            return "error: name must be 1-32 chars of [A-Za-z0-9_-]"
        path = os.path.join(self.run_dir, name + ".aig")
        self.sess.write(path)
        return f"wrote {path}"

    def call(self, name, args):
        fn = {"run": self.run, "status": self.status, "checkpoint": self.checkpoint, "restore": self.restore,
              "discard": self.discard, "show_flow": self.show_flow, "write": self.write}.get(name)
        if fn is None:
            raise ValueError(f"unknown tool {name}")
        self.n_calls += 1
        return fn(**args)

    def close(self):
        self._save_best()
        self.sess.close()


def respond(msg_id, result=None, error=None):
    m = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        m["error"] = error
    else:
        m["result"] = result
    sys.stdout.write(json.dumps(m) + "\n")
    sys.stdout.flush()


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
            mid, method = msg.get("id"), msg.get("method")
            if mid is None:  # notification
                continue
            if method == "initialize":
                respond(mid, {"protocolVersion": msg.get("params", {}).get("protocolVersion", PROTOCOL),
                              "capabilities": {"tools": {}},
                              "serverInfo": {"name": "aig-explore", "version": "0.1"},
                              "instructions": instructions})
            elif method == "tools/list":
                respond(mid, {"tools": TOOLS})
            elif method == "tools/call":
                p = msg.get("params", {})
                try:
                    if ex is None:
                        ex = Explorer(cfg)
                    text, is_err = ex.call(p.get("name"), p.get("arguments") or {}), False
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
            ex.close()


if __name__ == "__main__":
    main()
