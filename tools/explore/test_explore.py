"""Driver and MCP server tests; no LLM needed.

Most tests use fake_aig.py.  With AIG_BINARY set to a built `aig`, the last class also
drives the real binary; it needs a CUDA device and is skipped when the AIG_CUDA_PROBE
executable reports none.
"""

import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from aigdriver import (OPT_COMMANDS, AigCrash, AigError, CheckpointUsage, Session, Stats,  # noqa: E402
                       flow_script, fmt_path, replay, validate_command, with_depth_cap)
from objective import score  # noqa: E402


def request_best_write(sock_path, timeout_s=30):
    """Client of the MCP server's control socket: write the best state now."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
        c.settimeout(timeout_s)
        c.connect(sock_path)
        c.sendall(b"write_best\n")
        with c.makefile("r", encoding="utf-8") as f:
            return f.readline().strip()


FAKE = os.path.join(HERE, "fake_aig.py")
FIXTURES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "tests", "fixtures", "aiger")


class Parsing(unittest.TestCase):
    def test_stats(self):
        s = Stats.parse("ands=12 depth=3 pis=4 pos=5 last_ms=3.250")
        self.assertEqual((s.ands, s.depth, s.pis, s.pos, s.last_ms), (12, 3, 4, 5, 3.25))
        for bad in ["garbage", "ands=12 depth=3 pis=4 pos=5"]:  # last_ms is required
            with self.assertRaises(AigCrash):
                Stats.parse(bad)

    def test_checkpoint_usage(self):
        u = CheckpointUsage.parse(["checkpoint name=input ands=9 depth=3 bytes=80 storage=delta",
                                   "checkpoint name=a ands=7 depth=2 bytes=0 storage=live",
                                   "checkpoints count=2 bytes=120 graph_bytes=60"])
        self.assertEqual(u.names, {"input": (80, "delta"), "a": (0, "live")})
        self.assertEqual((u.total_bytes, u.graph_bytes), (120, 60))
        self.assertIn("2.00x one graph copy", u.short())
        self.assertEqual(CheckpointUsage.parse(["checkpoints count=0 bytes=0 graph_bytes=8"]).names, {})
        for bad in [[], ["checkpoints count=1 bytes=0 graph_bytes=8"], ["junk", "checkpoints count=1 bytes=0 graph_bytes=8"]]:
            with self.assertRaises(AigCrash):
                CheckpointUsage.parse(bad)

    def test_validate(self):
        self.assertEqual(validate_command(" resub  -K 8 -N 2 "), ["resub", "-K", "8", "-N", "2"])
        for flow in ["kick3", "qualrs", "depthrs", "cleanrs", "polish"]:
            self.assertEqual(validate_command(flow), [flow])
        for bad in ["", "read x.aig", "write /tmp/x", "rewrite\nwrite /x", "rewrite # c", "rewrite ;ls",
                    "fraig $(x)", "quit"]:
            with self.assertRaises(ValueError, msg=bad):
                validate_command(bad)

    def test_allowlist_matches_engine(self):
        """Every engine command that optimizes the graph is open to the explorer."""
        source = open(os.path.join(HERE, "..", "..", "src", "cli", "command_loop.cpp")).read()
        names = set()
        for table in ("const Command kCommands[]", "const Flow kFlows[]"):
            body = source.split(table, 1)[1].split("\n};", 1)[0]
            names |= set(re.findall(r'^\s*\{"([a-z_0-9]+)",', body, re.M)) | set(re.findall(r'\{"([a-z_0-9]+)", *cmd_', body))
        others = {"read", "write", "stats", "run", "checkpoint", "restore", "discard", "checkpoints",
                  "rewrite_pair"}  # rewrite_pair is not implemented
        self.assertLess(others, names)
        self.assertEqual(names - others, OPT_COMMANDS)

    def test_depth_cap(self):
        self.assertEqual(with_depth_cap("rewrite -z", 30), "rewrite -z --max-depth 30")
        self.assertEqual(with_depth_cap("balance --max-depth 20", 30), "balance --max-depth 20")
        self.assertEqual(with_depth_cap("balance", None), "balance")
        self.assertEqual(with_depth_cap("balance --max-depth 99", None), "balance --max-depth 99")

    def test_explicit_depth_above_cap_rejected(self):
        self.assertEqual(with_depth_cap("rewrite --max-depth 20", 20), "rewrite --max-depth 20")
        for bad in ["rewrite --max-depth 99", "resyn2rs --max-depth 21", "rewrite --max-depth", "rewrite --max-depth x"]:
            with self.assertRaises(ValueError, msg=bad):
                with_depth_cap(bad, 20)

    def test_fmt_path(self):
        self.assertEqual(fmt_path("/a/b.aig"), "/a/b.aig")
        self.assertEqual(fmt_path("/a b/c.aig"), '"/a b/c.aig"')
        for bad in ['/a"b', "/a\nb", "/a\rb", ""]:
            with self.assertRaises(ValueError, msg=bad):
                fmt_path(bad)
        self.assertEqual(flow_script("/a b/in.aig", ["b"], "/c d/o.aig"),
                         'read "/a b/in.aig"\nb\nstats\nwrite "/c d/o.aig"\n')

    def test_objective(self):
        self.assertEqual(score("ands", 100, 10, 10), 100)
        self.assertTrue(math.isinf(score("ands", 100, 11, 10)))
        self.assertEqual(score("adp", 100, 10, None), 1000)

    def test_flow_script(self):
        self.assertEqual(flow_script("in.aig", ["b --max-depth 3"], "o.aig"),
                         "read in.aig\nb --max-depth 3\nstats\nwrite o.aig\n")


class FakeSession(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.graph = os.path.join(self.tmp.name, "in.aig")
        open(self.graph, "w").write("fake")
        self.trace = os.path.join(self.tmp.name, "trace.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def session(self, **kw):
        os.environ.pop("FAKE_AIG_NO_CHECKPOINTS", None)
        kw.setdefault("lock_path", os.path.join(self.tmp.name, "lock"))
        return Session(FAKE, self.graph, depth_cap=20, trace_path=self.trace, **kw)

    def test_replay_stops_on_error(self):
        out = os.path.join(self.tmp.name, "output.aig")
        with self.assertRaises(AigError):
            replay(FAKE, self.graph, ["rewrite --max-depth 3"], out, None)
        self.assertFalse(os.path.exists(out))
        self.assertEqual(replay(FAKE, self.graph, ["balance"], out, None)["depth"], 19)
        self.assertTrue(os.path.isfile(out))

    def test_run_and_error(self):
        s = self.session()
        r, st = s.run("rewrite")
        self.assertTrue(r.ok)
        self.assertEqual((st.ands, s.flow), (900, ["rewrite --max-depth 20"]))
        r, st = s.run("balance --max-depth 3")
        self.assertFalse(r.ok)
        self.assertIn("below the current depth", r.error)
        self.assertEqual((st.ands, len(s.flow)), (900, 1))  # unchanged
        self.assertEqual(s.engine_ms, 3.0)  # the engine's last_ms, failed commands included
        s.close()
        recs = [json.loads(l) for l in open(self.trace)]
        self.assertEqual([r["kind"] for r in recs], ["read", "opt", "opt"])
        self.assertEqual(recs[2]["ok"], False)
        self.assertEqual(recs[1]["engine_cmd_ms"], 1.5)

    def test_partial_failure_keeps_flow(self):
        s = self.session()
        r, st = s.run("kick3 --partial")
        self.assertFalse(r.ok)
        self.assertEqual((st.ands, s.stats.ands), (900, 900))
        self.assertEqual(s.flow, ["rewrite --max-depth 20"])  # replayable: the named step only
        s.close()

    def test_unnamed_partial_change_is_a_crash(self):
        s = self.session()
        with self.assertRaisesRegex(AigCrash, "without listing committed steps"):
            s.run("kick3 --silent-partial")

    def test_checkpoints(self):
        s = self.session()
        s.checkpoint("input")
        self.assertEqual(s.usage.names, {"input": (0, "live")})
        s.run("rewrite")  # the pass refreshes the memory report
        self.assertEqual((s.usage.total_bytes, s.usage.graph_bytes), (8000, 7200))
        s.checkpoint("a")
        s.run("rewrite")
        self.assertEqual(s.usage.total_bytes, 8000 + 7200)
        self.assertEqual(s.restore("a").ands, 900)
        self.assertEqual(s.flow, ["rewrite --max-depth 20"])
        self.assertEqual(s.usage.names["a"], (0, "live"))
        self.assertEqual(s.restore("input").ands, 1000)
        self.assertEqual(s.flow, [])
        self.assertEqual(s.restore("a").ands, 900)  # a restored checkpoint stays
        s.discard("a")
        self.assertEqual(list(s.usage.names), ["input"])
        self.assertEqual(s.peak_checkpoint_bytes, 8000 + 7200)
        with self.assertRaises(ValueError):
            s.restore("a")
        with self.assertRaises(ValueError):
            s.discard("a")
        with self.assertRaises(ValueError):
            s.checkpoint("../x")
        s.close()
        kinds = [json.loads(l)["kind"] for l in open(self.trace)]
        self.assertEqual(kinds.count("restore"), 3)

    def test_depth_above_cap_never_reaches_engine(self):
        s = self.session()
        with self.assertRaises(ValueError):
            s.run("rewrite --max-depth 99")
        self.assertEqual((s.flow, s.stats.ands), ([], 1000))
        s.close()

    def test_path_with_space_and_checkpoint_names(self):
        d = os.path.join(self.tmp.name, "a dir")
        os.mkdir(d)
        graph = os.path.join(d, "in put.aig")
        open(graph, "w").write("fake")
        s = Session(FAKE, graph, lock_path=None)
        s.run("rewrite")
        out = os.path.join(d, "out file.aig")
        s.write(out)
        self.assertEqual(json.load(open(out))["ands"], 900)
        s.checkpoint("a.b-c_1")
        for bad in ["trial one", "a/b", "", 'q"', "x\n", "-z"]:
            with self.assertRaises(ValueError, msg=bad):
                s.checkpoint(bad)
        with self.assertRaises(ValueError):
            Session(FAKE, os.path.join(d, 'bad"name.aig'), lock_path=None)
        s.close()

    def test_failed_composite_records_committed_prefix(self):
        os.environ["FAKE_AIG_RESYN2RS_FAIL_AFTER"] = "3"
        try:
            s = self.session()
            s.checkpoint("input")
            r, st = s.run("resyn2rs")
        finally:
            os.environ.pop("FAKE_AIG_RESYN2RS_FAIL_AFTER")
        self.assertFalse(r.ok)
        self.assertEqual(r.committed, ["balance --max-depth 20", "resub -K 6 -N 2 -F 2 --max-depth 20",
                                       "rewrite --max-depth 20"])
        self.assertEqual(s.flow, r.committed)
        self.assertEqual((st.ands, s.stats.ands, s.stats.depth), (729, 729, 19))  # cache follows the engine
        self.assertEqual(s.checkpoint("after").flow, r.committed)
        s.close()

    def test_failed_resyn2rs_records_selected_levels(self):
        os.environ["FAKE_AIG_RESYN2RS_FAIL_AFTER"] = "6"
        try:
            with self.session() as s:
                s.checkpoint("input")
                for cmd, levels in (("resyn2rs", 3), ("resyn2rs -F 0", 0)):
                    s.restore("input")
                    r, _ = s.run(cmd)
                    self.assertFalse(r.ok)
                    self.assertEqual(r.committed[-1], f"resub -K 8 -N 2 -F {levels} --max-depth 20")
        finally:
            os.environ.pop("FAKE_AIG_RESYN2RS_FAIL_AFTER")

    def test_engine_without_checkpoints(self):
        os.environ["FAKE_AIG_NO_CHECKPOINTS"] = "1"
        try:
            with self.assertRaisesRegex(AigError, "no checkpoint commands"):
                Session(FAKE, self.graph, lock_path=None)
        finally:
            os.environ.pop("FAKE_AIG_NO_CHECKPOINTS")

    def test_timeout_kills(self):
        s = self.session(timeout_s=0.5)
        with self.assertRaises(AigCrash):
            s.run("rewrite --hang")
        self.assertIsNotNone(s.proc.proc.poll())
        s.close()

    def test_crash(self):
        s = self.session()
        with self.assertRaises(AigCrash):
            s.run("rewrite --crash")
        s.close()

    def test_failed_read_closes_process(self):
        procs = []
        orig = Session._start

        def spy(sess):
            procs.append(sess.proc.proc)
            orig(sess)
        Session._start = spy
        try:
            with self.assertRaises(Exception):
                Session(FAKE, os.path.join(self.tmp.name, "missing.aig"), lock_path=None)
        finally:
            Session._start = orig
        self.assertIsNotNone(procs[0].wait(timeout=10))

    def test_rejects_disallowed(self):
        s = self.session()
        with self.assertRaises(ValueError):
            s.run("write /etc/passwd")
        s.close()


class McpProc:
    """One mcp_server.py process driven over stdio; `call` returns (text, isError)."""

    def __init__(self, d, env=None, **cfg):
        self.dir = d
        graph = cfg.pop("graph", None) or os.path.join(d, "in.aig")
        open(graph, "w").write("fake")
        self.sock = os.path.join(d, "ctl.sock")
        cfg = {"binary": FAKE, "graph": graph, "depth_cap": 20, "run_dir": d, "lock_path": os.path.join(d, "lock"),
               "write_best": True, "control_socket": self.sock, **cfg}
        cfg = {k: v for k, v in cfg.items() if v is not None}
        cfgp = os.path.join(d, "cfg.json")
        json.dump(cfg, open(cfgp, "w"))
        self.p = subprocess.Popen([sys.executable, os.path.join(HERE, "mcp_server.py"), cfgp],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                  env={**os.environ, **(env or {})})
        self.n = 0

    def raw(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def call(self, name, args=None):
        self.n += 1
        r = self.raw(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": "tools/call",
                                 "params": {"name": name, "arguments": args or {}}}))
        return r["result"]["content"][0]["text"], r["result"]["isError"]

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=30)


class Server(unittest.TestCase):
    def test_failed_resyn2rs_reports_committed_steps(self):
        with tempfile.TemporaryDirectory() as d:
            m = McpProc(d, env={"FAKE_AIG_RESYN2RS_FAIL_AFTER": "2"})
            try:
                text, err = m.call("run", {"commands": ["resyn2rs", "rewrite"]})
                self.assertTrue(err)
                self.assertIn("2 step(s) committed", text)
                self.assertIn("graph CHANGED: ands=810", text)
                self.assertNotIn("unchanged", text)
                self.assertNotIn("rewrite ->", text)  # the batch stops at the failure
                self.assertEqual(m.call("show_flow")[0], "balance --max-depth 20\nresub -K 6 -N 2 -F 2 --max-depth 20")
                self.assertTrue(m.call("status")[0].startswith("current: ands=810 depth=19 flow=2 cmds"))
                self.assertIn("best: ands=810", text)  # the committed state counted as a new best
            finally:
                m.close()

    def test_write_cannot_clobber_best_export(self):
        with tempfile.TemporaryDirectory() as d:
            m = McpProc(d)
            best = os.path.join(d, "best_state.aig")
            try:
                m.call("run", {"commands": ["rewrite"]})
                self.assertEqual(request_best_write(m.sock), "ok " + best)
                m.call("restore", {"name": "input"})
                text, err = m.call("write", {"name": "best_state"})  # the audit's repro
                self.assertTrue(err, text)
                self.assertEqual(json.load(open(best))["ands"], 900)
                # a file changed behind the explorer's back is rewritten, not trusted
                json.dump({"ands": 1, "depth": 1}, open(best, "w"))
                self.assertEqual(request_best_write(m.sock), "ok " + best)
                self.assertEqual(json.load(open(best))["ands"], 900)
            finally:
                m.close()

    def test_input_is_first_best_when_feasible(self):
        with tempfile.TemporaryDirectory() as d:
            m = McpProc(d, depth_limit=20)
            try:
                self.assertIn("best: ands=1000", m.call("status")[0])
                m.call("run", {"commands": ["rewrite --max-depth 20"]})  # 900/20 beats the input
                m.call("restore", {"name": "input"})
                self.assertFalse(m.call("restore", {"name": "best"})[1])
            finally:
                m.close()
        with tempfile.TemporaryDirectory() as d:
            m = McpProc(d, depth_limit=20)
            try:
                m.call("status")
                out = request_best_write(m.sock)
                self.assertEqual(out, "ok " + os.path.join(d, "best_state.aig"))
                self.assertEqual(json.load(open(os.path.join(d, "best_state.aig")))["ands"], 1000)
            finally:
                m.close()
        with tempfile.TemporaryDirectory() as d:  # infeasible input: no best until a feasible result
            m = McpProc(d, depth_limit=18)
            try:
                self.assertTrue(m.call("restore", {"name": "best"})[1])
                self.assertEqual(request_best_write(m.sock), "ok")  # no best file path
                m.call("run", {"commands": ["b", "b"]})  # 810/19 infeasible, 729/18 feasible
                self.assertEqual(m.call("show_flow", {"which": "best"})[0].count("\n"), 1)
                self.assertFalse(m.call("restore", {"name": "best"})[1])
            finally:
                m.close()

    def test_malformed_jsonrpc_keeps_session(self):
        with tempfile.TemporaryDirectory() as d:
            m = McpProc(d)
            try:
                for bad in ["[]", "5", '"x"', "null"]:
                    r = m.raw(bad)
                    self.assertEqual((r["error"]["code"], r["id"]), (-32600, None), bad)
                r = m.raw(json.dumps({"jsonrpc": "2.0", "id": 7, "method": "initialize", "params": []}))
                self.assertEqual((r["error"]["code"], r["id"]), (-32602, 7))
                r = m.raw(json.dumps({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": 3}))
                self.assertEqual((r["error"]["code"], r["id"]), (-32602, 8))
                r = m.raw(json.dumps({"jsonrpc": "2.0", "id": 9, "method": 5}))
                self.assertEqual((r["error"]["code"], r["id"]), (-32600, 9))
                r = m.raw(json.dumps({"jsonrpc": "2.0", "id": [1], "method": "ping"}))
                self.assertEqual((r["error"]["code"], r["id"]), (-32600, None))
                r = m.raw(json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}))
                self.assertEqual((r["id"], r["result"]), (10, {}))
                m.p.stdin.close()
                self.assertEqual(m.p.wait(timeout=30), 0)
            finally:
                m.p.stdin.close() if not m.p.stdin.closed else None

    def test_tool_arguments_validated(self):
        with tempfile.TemporaryDirectory() as d:
            m = McpProc(d)
            try:
                bad = [("run", {"commands": ["b"] * 21}), ("run", {"commands": []}), ("run", {"commands": "b"}),
                       ("run", {"commands": [1]}), ("run", {}), ("run", {"commands": ["b"], "x": 1}),
                       ("show_flow", {"which": "nope"}), ("write", {"name": "a/b"}), ("write", {"name": 5}),
                       ("write", {}), ("checkpoint", {"name": "trial one"}), ("restore", {"name": ["a"]}),
                       ("status", {"x": 1})]
                for name, args in bad:
                    text, err = m.call(name, args)
                    self.assertTrue(err, (name, args, text))
                self.assertTrue(m.call("run", {"commands": ["b"], })[0].startswith("b -> ands=900"))  # nothing ran before
                self.assertEqual(m.call("show_flow")[0].count("\n"), 0)
                self.assertTrue(m.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/call",
                                                            "params": {"name": "run", "arguments": []}}) + "\n"))
                m.p.stdin.flush()
                self.assertTrue(json.loads(m.p.stdout.readline())["result"]["isError"])
                text, err = m.call("run", {"commands": ["b", "rewrite --max-depth 99", "b"]})
                self.assertTrue(err)  # the first one ran, the second was rejected, the third not tried
                self.assertIn("b -> ands=", text)
                self.assertIn("rewrite --max-depth 99 -> rejected: --max-depth 99 is above the depth cap 20", text)
                self.assertEqual(len([l for l in text.splitlines() if l.startswith(("b ->", "rewrite"))]), 2)
                self.assertFalse(m.call("run", {"commands": ["b"] * 20})[1])  # 20 is allowed
            finally:
                m.close()

    def test_protocol_best_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            graph = os.path.join(d, "in.aig")
            open(graph, "w").write("fake")
            cfg = {"binary": FAKE, "graph": graph, "depth_cap": 20, "depth_limit": 18,
                   "run_dir": d, "max_commands": 4, "lock_path": os.path.join(d, "lock"), "write_best": True}
            cfgp = os.path.join(d, "cfg.json")
            json.dump(cfg, open(cfgp, "w"))
            msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                     "params": {"name": "run", "arguments": {"commands": ["rewrite", "b", "b", "b", "b"]}}},
                    {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                     "params": {"name": "restore", "arguments": {"name": "nope"}}},
                    {"jsonrpc": "2.0", "id": 5, "method": "nosuch"},
                    {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
                     "params": {"name": "checkpoint", "arguments": {"name": "a"}}},
                    {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                     "params": {"name": "restore", "arguments": {"name": "input"}}},
                    {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "status"}},
                    {"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                     "params": {"name": "discard", "arguments": {"name": "input"}}},
                    {"jsonrpc": "2.0", "id": 10, "method": "tools/call",
                     "params": {"name": "checkpoint", "arguments": {"name": "best"}}},
                    {"jsonrpc": "2.0", "id": 11, "method": "tools/call",
                     "params": {"name": "checkpoint", "arguments": {"name": "_current"}}}]
            p = subprocess.run([sys.executable, os.path.join(HERE, "mcp_server.py"), cfgp],
                               input="".join(json.dumps(m) + "\n" for m in msgs), capture_output=True, text=True,
                               timeout=60)
            replies = {m["id"]: m for m in map(json.loads, p.stdout.splitlines())}
            self.assertEqual(sorted(replies), list(range(1, 12)))
            self.assertIn("tools", replies[1]["result"]["capabilities"])
            self.assertIn("run", [t["name"] for t in replies[2]["result"]["tools"]])
            text = replies[3]["result"]["content"][0]["text"]
            # 1000 -> 900 (depth 20) -> b 810/19 (both over the limit 18, never best) -> b 729/18 *best*
            # -> b 657/17 *best* -> STOP
            self.assertNotIn("*best*", text.splitlines()[0])
            self.assertIn("b -> ands=729 (-81) depth=18 (-1) ", text)
            self.assertIn("progress: best ands over engine time:", text)
            self.assertIn("STOP", text)
            self.assertTrue(replies[4]["result"]["isError"])
            self.assertEqual(replies[5]["error"]["code"], -32601)
            text = {i: replies[i]["result"]["content"][0]["text"] for i in (6, 7, 8, 9, 10)}
            self.assertIn("checkpoint memory 0.01 MB for 3 checkpoints", text[6])  # input: 8 * 1000 bytes
            self.assertTrue(text[7].startswith("restored input: ands=1000 depth=20 flow=0 cmds"))
            # `best` follows every new best; `a` was saved on the same state, so it hangs under it
            self.assertIn("\n  input: 1000/20 +0 cmds, 0.00 MB\n    best: 657/17 +4 cmds, 0.01 MB\n"
                          "      a: 657/17 +0 cmds, ", text[8])
            self.assertIn("current: ands=1000 depth=20, +0 cmds after input", text[8])
            self.assertIn("cannot be discarded", text[9])
            self.assertIn("kept by the explorer", text[10])
            self.assertTrue(all(replies[i]["result"]["isError"] for i in (9, 10, 11)))
            self.assertTrue(os.path.exists(os.path.join(d, "best_state.aig")))  # written at close
            best = json.load(open(os.path.join(d, "best.json")))
            self.assertEqual((best["ands"], best["depth"], len(best["flow"])), (657, 17, 4))
            self.assertEqual((best["peak_checkpoint_bytes"], best["graph_bytes"]), (13832, 8000))  # input + best(729) while current is 657; a is live
            prog = json.load(open(os.path.join(d, "progress.json")))
            self.assertEqual((prog["commands"], prog["improvements"], prog["exhausted"]), (4, 2, True))

    def test_control_socket_writes_best(self):
        with tempfile.TemporaryDirectory() as d:
            m = McpProc(d)
            try:
                self.assertIn("*best*", m.call("run", {"commands": ["rewrite", "b"]})[0])  # best 810/19
                m.call("restore", {"name": "input"})
                m.call("run", {"commands": ["rewrite"]})  # branch: current 900/20 is not the best
                path = os.path.join(d, "best_state.aig")
                self.assertEqual(request_best_write(m.sock), "ok " + path)  # stdin still open: server alive
                with open(path) as f:
                    self.assertEqual(json.load(f), {"ands": 810, "depth": 19})  # the best graph, not the current
                # the session is back on the branch the LLM was on, and the scratch checkpoint is gone
                st = m.call("status")[0]
                self.assertTrue(st.startswith("current: ands=900 depth=20 flow=1 cmds"), st)
                self.assertNotIn("_current", st)
            finally:
                m.close()

    def test_sigterm_cleans_up(self):
        with tempfile.TemporaryDirectory() as d:
            m = McpProc(d, control_socket=None)
            try:
                self.assertIn("ands=900", m.call("run", {"commands": ["rewrite"]})[0])
                self.assertFalse(os.path.exists(os.path.join(d, "best_state.aig")))
                m.p.terminate()
                # only the SIGTERM handler runs close(): exit status 128+15 and the fallback best export
                self.assertEqual(m.p.wait(timeout=30), 128 + signal.SIGTERM)
                with open(os.path.join(d, "best_state.aig")) as f:
                    self.assertEqual(json.load(f)["ands"], 900)
            finally:
                m.p.stdin.close()


def cuda_device_present() -> bool:
    probe = os.environ.get("AIG_CUDA_PROBE")
    # 77 means no device; any other failure runs the test so a broken setup fails.
    return not probe or subprocess.run([probe], capture_output=True).returncode != 77


@unittest.skipUnless(os.environ.get("AIG_BINARY"), "set AIG_BINARY to test the real binary")
@unittest.skipUnless(cuda_device_present(), "no CUDA device")
class RealBinary(unittest.TestCase):
    def test_session_and_replay(self):
        binary = os.environ["AIG_BINARY"]
        graph = os.path.join(FIXTURES, "redundant.aig")
        s = Session(binary, graph, depth_cap=None, lock_path=None)
        s.checkpoint("input")
        self.assertIn(s.usage.names["input"][1], ("live", "full", "delta"))
        self.assertGreater(s.usage.graph_bytes, 0)
        r, st = s.run("rewrite")
        self.assertTrue(r.ok)
        s.run("balance")
        r, _ = s.run("refactor -N 1")  # out of range
        self.assertFalse(r.ok)
        flow, final = list(s.flow), s.stats
        self.assertEqual(set(s.checkpoint_usage().names), {"input"})
        self.assertEqual(s.restore("input").ands, s.input_stats.ands)
        s.close()
        rep = replay(binary, graph, flow, None, None)
        self.assertEqual((rep["ands"], rep["depth"]), (final.ands, final.depth))


if __name__ == "__main__":
    unittest.main()
