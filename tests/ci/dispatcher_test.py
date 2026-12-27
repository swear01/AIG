#!/usr/bin/env python3
"""ci/dispatch/dispatcher.py with a fake Colab, GitHub and clock: which machine it picks, which
requests it refuses, and that no way out of a run leaves a runtime behind."""
import json
import pathlib
import re
import socket
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ci/dispatch"))
sys.dont_write_bytecode = True
import colab  # noqa: E402
import dispatcher  # noqa: E402

RUN = {"path": ".github/workflows/ci.yml", "run_attempt": 1, "status": "in_progress",
       "event": "pull_request", "head_repository": {"full_name": "o/r"}}


class Clock:
    def __init__(self):
        self.now = 1e9

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeColab:
    """Runtimes as the API shows them. `late`: a runtime appears this long after its creation,
    and a deletion before that succeeds without effect, as seen on the real service."""

    def __init__(self, clock):
        self.clock, self.alive, self.pending = clock, {}, {}
        self.create_errors, self.start_errors, self.list_errors = [], [], []
        self.late, self.status, self.deleted, self.code = 0, "listening", [], ""

    def _settle(self):
        for name, when in list(self.pending.items()):
            if self.clock.now >= when:
                self.alive[name] = self.pending.pop(name)

    def names(self):
        self._settle()
        if self.list_errors:
            raise self.list_errors.pop(0)
        return list(self.alive)

    def create(self, name, _accelerator):
        if self.late:
            self.pending[name] = self.clock.now + self.late
        elif not self.create_errors:
            self.alive[name] = self.clock.now
        if self.create_errors:
            raise self.create_errors.pop(0)

    def delete(self, name):
        self._settle()
        self.deleted.append(name)
        self.alive.pop(name, None)

    def run_python(self, _name, code):
        self.code = code
        if self.start_errors:
            raise self.start_errors.pop(0)
        return "started\n"

    def download(self, _name, _path):
        return self.status


def host(label, free, **more):
    return {"label": label, "ready": True, "busy": False, "locked": False, "free_mib": free,
            "min_free_mib": 6144} | more


class DispatcherTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.clock = Clock()
        self.colab = FakeColab(self.clock)
        self.config = types.SimpleNamespace(
            repo="o/r", workflow=".github/workflows/ci.yml", hosts=["a", "b"], accelerator="L4",
            daily_limit=3, state_dir=pathlib.Path(directory.name) / "state",
            socket=pathlib.Path(directory.name) / "run/socket")
        self.gh = []
        self.run_info = dict(RUN)
        self.said = []
        self.after = []  # threads the dispatcher started, run by finish()
        for target, name, value in (
                (dispatcher, "time", self.clock), (dispatcher, "gh", self.fake_gh),
                (dispatcher, "log", lambda *_: None)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.dispatcher = dispatcher.Dispatcher(self.config, self.colab)

    def fake_gh(self, *arguments):
        self.gh.append(arguments)
        if arguments[-1].endswith("generate-jitconfig"):
            return {"runner": {"id": 77}, "encoded_jit_config": "single-use"}
        return self.run_info

    def ask_colab(self, connected=lambda: True):
        thread = types.SimpleNamespace(Thread=lambda target, args: types.SimpleNamespace(
            start=lambda: self.after.append((target, args))))
        with mock.patch.object(dispatcher, "threading", thread):
            return self.dispatcher.colab(5, 1, self.said.append, connected)

    def finish(self):
        for target, args in self.after:
            target(*args)

    def assert_clean(self):
        self.clock.sleep(3600)
        self.assertEqual(self.colab.names(), [])
        self.assertEqual(self.dispatcher.state.runtimes(), {})

    # ---- picking

    def pick(self, *hosts):
        answers = dict(zip(self.config.hosts, hosts))
        with mock.patch.object(self.dispatcher, "probe", answers.get):
            return self.dispatcher.pick(self.said.append)

    def test_pick(self):
        full, free = host("full", 4000), host("free", 9000)
        self.assertEqual(self.pick(full, free), "free")
        self.assertEqual(self.pick(full, full), "colab")
        self.assertEqual(self.pick(None, None), "colab")
        self.assertEqual(self.pick(host("x", 9000, ready=False), None), "colab")
        self.assertEqual(self.pick(host("x", 9000, locked=True), None), "colab")
        self.assertEqual(self.pick(host("edge", 6144), None), "edge")

    def test_pick_prefers_an_idle_host_then_waits_for_a_busy_one(self):
        self.assertEqual(self.pick(host("x", 9000, busy=True), host("y", 7000)), "y")
        self.assertEqual(self.pick(host("z", 9000, busy=True), host("full", 1)), "z")

    def test_two_picks_in_a_row_use_both_hosts(self):
        hosts = host("x", 9000), host("y", 7000)
        self.assertEqual([self.pick(*hosts), self.pick(*hosts)], ["x", "y"])

    # ---- requests

    def test_malformed_requests(self):
        for line in (b"", b"[]", b"{", b'{"op":"pick"}', b'{"op":"rm","run":1,"attempt":1}',
                     b'{"op":"pick","run":"1; ls","attempt":1}', b'{"op":"pick","run":-1,"attempt":1}',
                     b'{"op":"pick","run":true,"attempt":1}', b'{"op":"pick","run":1,"attempt":0}'):
            with self.assertRaises(dispatcher.Refused):
                dispatcher.parse(line)
        self.assertEqual(dispatcher.parse(b'{"op":"colab","run":12,"attempt":2}'), ("colab", 12, 2))

    def test_only_a_live_run_of_this_workflow_and_repository(self):
        self.dispatcher.check_run(5, 1)
        for change in ({"path": "other.yml"}, {"status": "completed"}, {"run_attempt": 2},
                       {"event": "issue_comment"}, {"head_repository": {"full_name": "fork/r"}},
                       {"head_repository": None}):
            self.run_info = RUN | change
            with self.assertRaises(dispatcher.Refused):
                self.dispatcher.check_run(5, 1)

    def exchange(self, request):
        ours, theirs = socket.socketpair()
        with ours:
            ours.sendall(json.dumps(request).encode())
            self.dispatcher.answer(theirs)
            return [json.loads(line) for line in ours.makefile()]

    def test_without_github_only_picking_works(self):
        silent = mock.patch.object(dispatcher, "gh", side_effect=dispatcher.NoAnswer("silence"))
        with silent, mock.patch.object(self.dispatcher, "probe", lambda _: host("x", 9000)):
            self.assertEqual(self.exchange({"op": "pick", "run": 5, "attempt": 1})[-1],
                             {"label": "x"})
            self.assertEqual(self.exchange({"op": "colab", "run": 5, "attempt": 1}),
                             [{"error": "silence"}])
        self.run_info = RUN | {"status": "completed"}
        self.assertIn("error", self.exchange({"op": "pick", "run": 5, "attempt": 1})[-1])
        self.assert_clean()

    def test_answers_hide_internal_errors(self):
        with mock.patch.object(self.dispatcher, "pick", side_effect=ValueError("secret-host")):
            answer = self.exchange({"op": "pick", "run": 5, "attempt": 1})
        self.assertEqual(answer, [{"error": "the dispatcher failed"}])

    def test_colab_error_text_stays_private(self):
        error = colab.ColabError("Project 'my-project' was denied", "USER_PROJECT_DENIED")
        self.colab.create_errors = [error] * 3
        answer = self.exchange({"op": "colab", "run": 5, "attempt": 1})
        self.assertIn("USER_PROJECT_DENIED", json.dumps(answer))
        self.assertNotIn("my-project", json.dumps(answer))
        self.assertIn("no GPU is available", answer[-1]["error"])
        self.assert_clean()

    # ---- runtimes

    def test_a_run_from_start_to_end(self):
        label = self.ask_colab()
        self.assertRegex(label, r"^aig-ci-5-1-[0-9a-f]{6}$")
        self.assertEqual(self.colab.names(), [label])
        self.assertIn("single-use", self.colab.code)
        compile(self.colab.code, "start", "exec")
        self.colab.status = "done"
        self.finish()
        self.assert_clean()
        self.assertIn("repos/o/r/actions/runners/77", self.gh[-1])

    def test_a_runtime_that_never_ends_is_deleted(self):
        self.ask_colab()
        self.colab.status = "working"
        self.finish()
        self.assert_clean()

    def test_lost_connection_is_retried(self):
        self.colab.start_errors = [colab.ColabError("lost", "CONNECTION")] * 2
        label = self.ask_colab()
        self.assertEqual(self.colab.names(), [label])

    def test_failed_start_removes_the_runtime_and_tries_again(self):
        self.colab.start_errors = [colab.ColabError("lost", "CONNECTION")] * 5
        label = self.ask_colab()
        self.assertEqual(self.colab.names(), [label])
        self.assertEqual(self.dispatcher.state.runtimes().keys(), {label})

    def test_runtime_that_appears_after_its_deletion(self):
        self.colab.late = 100
        self.colab.create_errors = [colab.ColabError("late", "TIMEOUT")] * 3
        with self.assertRaises(dispatcher.Refused):
            self.ask_colab()
        self.assert_clean()

    def test_failed_listing_is_not_taken_for_gone(self):
        self.colab.alive["aig-ci-1"] = 0
        with self.dispatcher.state.edit() as data:
            data["runtimes"]["aig-ci-1"] = {"created": self.clock.now, "ready": True}
        self.colab.list_errors = [colab.ColabError("network")] * 10**6
        self.assertFalse(self.dispatcher.remove("aig-ci-1"))
        self.assertIn("aig-ci-1", self.dispatcher.state.runtimes())

    def test_cancelled_while_preparing(self):
        self.colab.status = "preparing"
        with self.assertRaises(ConnectionError):
            self.ask_colab(connected=lambda: self.colab.names() == [])
        self.assert_clean()

    def test_one_runtime_at_a_time(self):
        self.ask_colab()
        with self.assertRaisesRegex(dispatcher.Refused, "in use by another run"):
            self.ask_colab()
        self.assertEqual(len(self.colab.names()), 1)

    def test_daily_limit(self):
        self.colab.status = "done"
        with mock.patch.object(self.dispatcher, "start"):
            for _ in range(3):
                self.ask_colab()
                self.finish()
                self.after.clear()
            with self.assertRaisesRegex(dispatcher.Refused, "limit"):
                self.ask_colab()

    # ---- after a crash

    def restart(self):
        started = []
        with mock.patch.object(dispatcher.threading, "Thread", lambda target, args: types.SimpleNamespace(
                start=lambda: started.append((target, args)))):
            dispatcher.Dispatcher(self.config, self.colab).recover()
        for target, args in started:
            target(*args)

    def test_killed_while_creating(self):
        class Killed(BaseException):
            pass
        self.colab.late = 60
        with mock.patch.object(self.dispatcher, "remove"), \
                mock.patch.object(self.colab, "create", side_effect=Killed), self.assertRaises(Killed):
            self.ask_colab()
        name, = self.dispatcher.state.runtimes()
        self.colab.pending[name] = self.clock.now + 60
        self.restart()
        self.assert_clean()

    def test_killed_during_the_job_leaves_the_job_alone(self):
        label = self.ask_colab()
        self.colab.status = "working"
        seen = []
        real = self.colab.names
        with mock.patch.object(self.colab, "names", lambda: seen.append(list(self.colab.alive)) or real()):
            self.restart()
        self.assertGreater(seen.count([label]), 10)
        self.assert_clean()

    def test_sweep(self):
        self.colab.alive = {"aig-ci-unknown": 0, "aig-ci-old": 0, "aig-ci-live": 0, "someone-else": 0}
        with self.dispatcher.state.edit() as data:
            data["runtimes"] = {
                "aig-ci-old": {"created": self.clock.now - 7200, "ready": True},
                "aig-ci-live": {"created": self.clock.now, "ready": True}}
        self.assertTrue(self.dispatcher.sweep())
        self.assertEqual(sorted(self.colab.alive), ["aig-ci-live", "someone-else"])
        self.assertNotIn("someone-else", self.colab.deleted)

    # ---- files that have to agree

    def test_pins(self):
        pins = dispatcher.versions()
        script = (ROOT / "ci/dispatch/bootstrap.sh").read_text()
        for name in set(re.findall(r"\$\{?(\w+_(?:VERSION|SHA256|URL))\b", script)):
            self.assertIn(name, pins)
        self.assertIn(pins["ABC_COMMIT"][:12], pins["ABC_BINARY_URL"])
        self.assertRegex(pins["ABC_BINARY_SHA256"], r"^[0-9a-f]{64}$")


class SocketTest(unittest.TestCase):
    def test_is_open(self):
        ours, theirs = socket.socketpair()
        with theirs:
            theirs.settimeout(10)
            self.assertTrue(dispatcher.is_open(theirs))
            ours.close()
            self.assertFalse(dispatcher.is_open(theirs))

    def test_pick_client_and_server(self):
        import os
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "s"
            client = (ROOT / "ci/runner/ask.py").read_text().replace(
                "/run/aig-dispatch/socket", str(path))
            for answer, status, output in (({"label": "x"}, 0, "label=x\n"), ({"error": "full"}, 1, "")):
                path.unlink(missing_ok=True)
                with socket.socket(socket.AF_UNIX) as server:
                    server.bind(str(path))
                    server.listen(1)

                    def serve():
                        connection, _ = server.accept()
                        with connection:
                            self.assertEqual(dispatcher.parse(connection.recv(300)), ("pick", 9, 2))
                            connection.sendall(b'{"log": "hello"}\n' + json.dumps(answer).encode() + b"\n")
                    thread = threading.Thread(target=serve)
                    thread.start()
                    done = subprocess.run(
                        [sys.executable, "-c", client, "pick"], capture_output=True, text=True,
                        env=os.environ | {"GITHUB_RUN_ID": "9", "GITHUB_RUN_ATTEMPT": "2"}, check=False)
                    thread.join()
                self.assertEqual((done.returncode, done.stdout), (status, output))
                self.assertIn("hello", done.stderr)


if __name__ == "__main__":
    unittest.main()
