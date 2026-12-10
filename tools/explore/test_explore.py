"""Driver and MCP server tests; no LLM needed.

Most tests use fake_aig.py.  With AIG_BINARY set to a built `aig`, the last class also
drives the real binary; it needs a CUDA device and is skipped when the AIG_CUDA_PROBE
executable reports none.
"""

import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from aigdriver import (AigCrash, AigError, CheckpointUsage, Session, Stats, flow_script,  # noqa: E402
                       replay, validate_command, with_depth_cap)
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

    def test_depth_cap(self):
        self.assertEqual(with_depth_cap("rewrite -z", 30), "rewrite -z --max-depth 30")
        self.assertEqual(with_depth_cap("balance --max-depth 20", 30), "balance --max-depth 20")
        self.assertEqual(with_depth_cap("balance", None), "balance")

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
        self.assertEqual(s.flow, ["kick3 --partial --max-depth 20"])
        s.close()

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


class Server(unittest.TestCase):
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
            # 1000 -> 900 (depth 20, over the limit 18) -> b 810/19 -> b 729/18 *best* -> b 657/17 *best* -> STOP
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
            self.assertEqual((best["peak_checkpoint_bytes"], best["graph_bytes"]), (14480, 8000))  # input + best + a
            prog = json.load(open(os.path.join(d, "progress.json")))
            self.assertEqual((prog["commands"], prog["improvements"], prog["exhausted"]), (4, 3, True))

    def test_control_socket_writes_best(self):
        with tempfile.TemporaryDirectory() as d:
            graph = os.path.join(d, "in.aig")
            open(graph, "w").write("fake")
            sock = os.path.join(d, "ctl.sock")
            cfg = {"binary": FAKE, "graph": graph, "depth_cap": 20, "run_dir": d,
                   "lock_path": None, "write_best": True, "control_socket": sock}
            cfgp = os.path.join(d, "cfg.json")
            json.dump(cfg, open(cfgp, "w"))
            p = subprocess.Popen([sys.executable, os.path.join(HERE, "mcp_server.py"), cfgp],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            try:
                p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                    "name": "run", "arguments": {"commands": ["rewrite", "b"]}}}) + "\n")
                p.stdin.flush()
                self.assertIn("*best*", p.stdout.readline())
                reply = request_best_write(sock)  # stdin still open: server alive
                self.assertEqual(reply, "ok " + os.path.join(d, "best_state.aig"))
                # the session is back on the graph the LLM was on, and the scratch checkpoint is gone
                p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                          "params": {"name": "status"}}) + "\n")
                p.stdin.flush()
                st = json.loads(p.stdout.readline())["result"]["content"][0]["text"]
                self.assertTrue(st.startswith("current: ands=810 depth=19 flow=2 cmds"), st)
                self.assertNotIn("_current", st)
                self.assertTrue(os.path.exists(os.path.join(d, "best_state.aig")))
            finally:
                p.stdin.close()
                p.wait(timeout=30)

    def test_sigterm_cleans_up(self):
        with tempfile.TemporaryDirectory() as d:
            graph = os.path.join(d, "in.aig")
            open(graph, "w").write("fake")
            cfg = {"binary": FAKE, "graph": graph, "depth_cap": 20, "run_dir": d,
                   "lock_path": None}
            cfgp = os.path.join(d, "cfg.json")
            json.dump(cfg, open(cfgp, "w"))
            p = subprocess.Popen([sys.executable, os.path.join(HERE, "mcp_server.py"), cfgp],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                      "params": {"name": "run", "arguments": {"commands": ["rewrite"]}}}) + "\n")
            p.stdin.flush()
            self.assertIn("ands=900", p.stdout.readline())
            p.terminate()
            p.wait(timeout=30)
            self.assertEqual(json.load(open(os.path.join(d, "best.json")))["ands"], 900)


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
