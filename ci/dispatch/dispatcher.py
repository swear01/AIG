#!/usr/bin/env python3
"""Chooses where a CI run's GPU job runs, and runs the Colab fallback. See README.md.

  dispatcher.py serve   answer requests from the pick container (a Unix socket)
  dispatcher.py sweep   delete Colab runtimes that nobody looks after (a systemd timer)

A request comes from pull-request code, so it can only name one of two operations and a CI run,
and answers carry no host name, project or error text from an API.
"""
import concurrent.futures
import configparser
import contextlib
import datetime
import fcntl
import json
import os
import pathlib
import re
import secrets
import select
import socket
import subprocess
import sys
import threading
import time

import colab

HERE = pathlib.Path(__file__).resolve().parent
RUNNER_DIR = HERE.parent / "runner"
PREFIX = "aig-ci-"
REMOTE_DIR = "content/aig-ci"  # on the runtime, relative to its Jupyter root
RESERVE = 90        # seconds a picked host counts as busy until its runner shows the job
SLOT_WAIT = 1200    # longest wait for another run's runtime to end
CREATE_TRIES = 3
CREATE_PAUSE = 30
READY_WAIT = 480    # toolchain download and runner start on the runtime
LIFETIME = 2400     # the runtime releases itself after this; we delete it a little later
GRACE = 180
GONE_FOR = 120      # a runtime must stay absent this long: one can appear after its deletion
GIVE_UP = 1800


def log(*words):
    print(*words, flush=True)


def is_open(connection):
    """Whether the other side still waits. It sends nothing after its request, so a readable
    connection has ended."""
    return not select.select([connection], [], [], 0)[0]


class Refused(Exception):
    """The request cannot be served; the text is public."""


class NoAnswer(Refused):
    """GitHub is unreachable, or the account's hourly API limit is used up."""


class Config:
    def __init__(self, path):
        parser = configparser.ConfigParser()
        with open(path, encoding="utf-8") as f:
            parser.read_file(f)
        self.repo = parser["github"]["repo"]
        self.workflow = parser["github"].get("workflow", ".github/workflows/ci.yml")
        self.hosts = [h for h in parser["gpu"]["hosts"].split() if h]
        self.credentials = os.path.expanduser(parser["colab"]["credentials"])
        self.quota_project = parser["colab"]["quota_project"]
        self.accelerator = parser["colab"].get("accelerator", "L4")
        self.daily_limit = parser["colab"].getint("daily_limit", 12)
        self.state_dir = pathlib.Path(os.path.expanduser(parser["paths"]["state"]))
        self.socket = pathlib.Path(parser["paths"]["socket"])


class State:
    """The runtimes we are responsible for and today's count, on disk before Colab hears of them."""

    def __init__(self, directory):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._path = directory / "state.json"
        self._lock_path = directory / "lock"

    @contextlib.contextmanager
    def edit(self):
        with open(self._lock_path, "w", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = self._load()
            yield data
            temporary = self._path.with_suffix(".new")
            with open(temporary, "w", encoding="utf-8") as f:
                json.dump(data, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, self._path)

    def _load(self):
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"runtimes": {}, "day": "", "count": 0}

    def runtimes(self):
        with self.edit() as data:
            return dict(data["runtimes"])


def gh(*arguments):
    """The parsed answer of `gh api`. Raises NoAnswer when GitHub does not answer."""
    try:
        done = subprocess.run(["gh", "api", *arguments], capture_output=True, text=True,
                              timeout=60, check=True)
        return json.loads(done.stdout) if done.stdout.strip() else {}
    except (subprocess.SubprocessError, ValueError) as error:
        log("gh failed:", arguments[-1], getattr(error, "stderr", "") or type(error).__name__)
        raise NoAnswer("GitHub did not answer the dispatcher") from None


def versions():
    """The pinned versions of the runner image, so the runtime gets the same tools."""
    text = (RUNNER_DIR / "Dockerfile").read_text(encoding="utf-8")
    pins = dict(re.findall(r"^ARG (\w+)=(\S+)$", text, re.M))
    pins["CUDA_VERSION"] = re.search(r"^FROM nvidia/cuda:([\d.]+)-", text, re.M)[1]
    extra = (HERE / "pins").read_text(encoding="utf-8")
    return pins | dict(re.findall(r"^(\w+)=(\S+)$", extra, re.M))


class Dispatcher:
    def __init__(self, config, client=None):
        self.config = config
        self.state = State(config.state_dir)
        self.client = client or colab.Client(config.credentials, config.quota_project)
        self._lock = threading.Lock()
        self._reserved = {}

    # ---- requests -----------------------------------------------------------------------

    def check_run(self, run, attempt):
        """Only a live run of our workflow, from this repository, may ask."""
        info = gh(f"repos/{self.config.repo}/actions/runs/{run}")
        head = (info.get("head_repository") or {}).get("full_name")
        if (info.get("path") != self.config.workflow or info.get("run_attempt") != attempt
                or info.get("status") not in ("queued", "in_progress")
                or info.get("event") not in ("push", "pull_request") or head != self.config.repo):
            raise Refused("this is not a running CI run of this repository")

    def probe(self, host):
        """What runner.sh on the host says about its GPU, or None."""
        try:
            done = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host,
                 str(RUNNER_DIR / "runner.sh"), "probe"],
                capture_output=True, text=True, timeout=25, check=True, stdin=subprocess.DEVNULL)
            answer = json.loads(done.stdout.strip().splitlines()[-1])
            if not re.fullmatch(r"[a-z0-9-]{1,60}", answer["label"]):
                raise ValueError("label")
            return answer
        except (subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError) as error:
            log(f"no answer from {host}: {type(error).__name__}")
            return None

    def pick(self, say):
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            hosts = [a for a in pool.map(self.probe, self.config.hosts) if a]
        usable = []
        for h in hosts:
            enough = h["ready"] and not h["locked"] and h["free_mib"] >= h["min_free_mib"]
            log(f"{h['label']}: {h} -> {'usable' if enough else 'no'}")
            say(f"{h['label']}: {h['free_mib']} MiB free, needs {h['min_free_mib']}"
                + ("" if h["ready"] else ", no runner") + (", GPU reserved" if h["locked"] else "")
                + (", running a CI job" if h["busy"] else ""))
            if enough:
                usable.append(h)
        with self._lock:
            now = time.time()
            # An idle host first. A busy one frees up in minutes, sooner than Colab is done.
            usable.sort(key=lambda h: (h["busy"] or self._reserved.get(h["label"], 0) > now,
                                       -h["free_mib"]))
            if not usable:
                say("no own GPU is free")
                return "colab"
            label = usable[0]["label"]
            self._reserved[label] = now + RESERVE
            return label

    def take_slot(self, name, connected):
        """Records runtime `name` as ours. One at a time, and a limited number per day."""
        end = time.time() + SLOT_WAIT
        while True:
            with self.state.edit() as data:
                today = datetime.date.today().isoformat()
                if data["day"] != today:
                    data["day"], data["count"] = today, 0
                if data["count"] >= self.config.daily_limit:
                    raise Refused("no GPU is available: today's Colab limit is used up")
                if not data["runtimes"]:
                    data["runtimes"][name] = {"created": time.time(), "ready": False}
                    return
            if time.time() > end:
                raise Refused("no GPU is available: Colab is still in use by another run")
            if not connected():
                raise ConnectionError
            time.sleep(5)

    def colab(self, run, attempt, say, connected):
        """Starts a runtime with a runner for this run only; returns the runner's label."""
        reason = ""
        for number in range(1, CREATE_TRIES + 1):
            name = f"{PREFIX}{run}-{attempt}-{secrets.token_hex(3)}"
            self.take_slot(name, connected)
            try:
                say(f"creating a Colab {self.config.accelerator} (try {number} of {CREATE_TRIES})")
                self.client.create(name, self.config.accelerator)
                with self.state.edit() as data:
                    data["count"] += 1
                self.start(name, say, connected)
                with self.state.edit() as data:
                    data["runtimes"][name]["ready"] = True
                threading.Thread(target=self.look_after, args=(name,)).start()
                return name
            except colab.ColabError as error:
                log(f"{name}: {error} [{error.reason}]")
                reason = error.reason if re.fullmatch(r"[A-Z_]+", error.reason) else "FAILED"
                say(f"Colab did not provide a runner: {reason}")
                self.remove(name)
            except BaseException:
                self.remove(name)
                raise
            if number < CREATE_TRIES:
                time.sleep(CREATE_PAUSE)
        raise Refused(f"no GPU is available: own GPUs are full and Colab gave none ({reason})")

    def start(self, name, say, connected):
        """Prepares the runtime and waits until its runner listens for the job."""
        runner = gh("-X", "POST", "-f", f"name={name}", "-F", "runner_group_id=1",
                    "-f", "labels[]=self-hosted", "-f", f"labels[]={name}",
                    "-f", "work_folder=_work",
                    f"repos/{self.config.repo}/actions/runners/generate-jitconfig")
        with self.state.edit() as data:
            data["runtimes"][name]["runner"] = runner["runner"]["id"]
        files = {"bootstrap.sh": (HERE / "bootstrap.sh").read_text(encoding="utf-8"),
                 "job-started.sh": (RUNNER_DIR / "job-started.sh").read_text(encoding="utf-8")}
        environment = versions() | {
            "JITCONFIG": runner["encoded_jit_config"], "LIFETIME": str(LIFETIME)}
        # Safe to repeat: a second call finds the directory and starts nothing.
        code = (
            "import os, subprocess\n"
            f"files, extra = {files!r}, {environment!r}\n"
            "try:\n"
            f"    os.mkdir('/{REMOTE_DIR}', 0o755)\n"
            "except FileExistsError:\n"
            "    pass\n"
            "else:\n"
            "    for n, text in files.items():\n"
            f"        open('/{REMOTE_DIR}/' + n, 'w').write(text)\n"
            f"    subprocess.Popen(['setsid', 'bash', '/{REMOTE_DIR}/bootstrap.sh'],\n"
            "        env=dict(os.environ, **extra), stdin=subprocess.DEVNULL,\n"
            f"        stdout=open('/{REMOTE_DIR}/log', 'w'), stderr=subprocess.STDOUT)\n"
            "print('started')\n")
        for number in range(1, 6):
            try:
                if "started" in self.client.run_python(name, code):
                    break
                raise colab.ColabError("the program did not start", "CONNECTION")
            except colab.ColabError as error:
                log(f"{name}: start, try {number}: {error}")
                if number == 5:
                    raise
                time.sleep(5)
        say("preparing the toolchain")
        end = time.time() + READY_WAIT
        while time.time() < end:
            if not connected():
                raise ConnectionError
            status = (self.client.download(name, REMOTE_DIR + "/status") or "").strip()
            if status in ("listening", "working"):
                return
            if status.startswith("failed"):
                log(f"{name}: bootstrap log:\n{self.client.download(name, REMOTE_DIR + '/log')}")
                raise colab.ColabError("the runtime could not be prepared", "BOOTSTRAP")
            time.sleep(5)
        raise colab.ColabError("the runner did not come up in time", "TIMEOUT")

    # ---- the end of a runtime -----------------------------------------------------------

    def look_after(self, name):
        """Waits until the runtime released itself, finished or ran out of time; then cleans up."""
        entry = self.state.runtimes().get(name)
        if not entry:
            return  # the sweep was faster
        created = entry["created"]
        while time.time() < created + LIFETIME + GRACE:
            try:
                if name not in self.client.names():
                    break
            except colab.ColabError as error:
                log(f"{name}: cannot list the runtimes: {error}")
            else:
                if (self.client.download(name, REMOTE_DIR + "/status") or "").startswith("done"):
                    break
            time.sleep(20)
        self.remove(name)

    def remove(self, name):
        """Deletes a runtime until it has stayed absent, then forgets it. Asking once is not
        enough: a runtime that is still being created appears after a successful deletion. A
        listing that fails says nothing, so it starts the wait over."""
        end, absent_since = time.time() + GIVE_UP, None
        while time.time() < end:
            try:
                self.client.delete(name)
                if name in self.client.names():
                    absent_since = None
                else:
                    absent_since = absent_since or time.time()
            except colab.ColabError as error:
                log(f"{name}: not confirmed gone: {error}")
                absent_since = None
            if absent_since and time.time() - absent_since >= GONE_FOR:
                with self.state.edit() as data:
                    entry = data["runtimes"].pop(name, {})
                log(f"{name}: gone")
                self.forget_runner(entry.get("runner"))
                return True
            time.sleep(15)
        log(f"{name}: still not confirmed gone; the sweep goes on")
        return False

    def forget_runner(self, runner):
        """A runner that never got its job stays registered; one that did is already gone."""
        if runner:
            with contextlib.suppress(Refused):
                gh("-X", "DELETE", f"repos/{self.config.repo}/actions/runners/{runner}")

    def recover(self):
        """After a restart: a ready runtime does its job without us, a half-made one goes."""
        for name, entry in self.state.runtimes().items():
            log(f"{name}: found after a restart, ready={entry['ready']}")
            threading.Thread(target=self.look_after if entry["ready"] else self.remove,
                             args=(name,)).start()

    def sweep(self):
        """Deletes our runtimes that the state does not know or that are overdue. Independent of
        the server, which may be dead. Lists first: a runtime is in the state before it exists."""
        names = [n for n in self.client.names() if n.startswith(PREFIX)]
        known = self.state.runtimes()
        late = time.time() - LIFETIME - 2 * GRACE
        stale = {n for n in names if n not in known} | {
            n for n, entry in known.items() if entry["created"] < late}
        done = [self.remove(name) for name in sorted(stale)]
        return all(done)

    # ---- the socket ---------------------------------------------------------------------

    def answer(self, connection):
        with connection:
            def say(text):
                with contextlib.suppress(OSError):
                    connection.sendall(json.dumps({"log": text}).encode() + b"\n")

            try:
                connection.settimeout(10)
                operation, run, attempt = parse(connection.recv(300))
                log(f"request: {operation} for run {run} attempt {attempt}")
                try:
                    self.check_run(run, attempt)
                except NoAnswer:
                    # Picking spends nothing, and our own machines work without the API.
                    if operation != "pick":
                        raise
                label = (self.pick(say) if operation == "pick"
                         else self.colab(run, attempt, say, lambda: is_open(connection)))
                result = {"label": label}
            except Refused as error:
                result = {"error": str(error)}
            except (ConnectionError, TimeoutError):
                log("the requester went away")
                return
            except Exception as error:  # the service must outlive any one request
                log(f"internal error: {error!r}")
                result = {"error": "the dispatcher failed"}
            log("answer:", result)
            with contextlib.suppress(OSError):
                connection.sendall(json.dumps(result).encode() + b"\n")

    def serve(self):
        self.recover()
        path = self.config.socket
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        slots = threading.BoundedSemaphore(8)
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(path))
            path.chmod(0o600)
            server.listen(8)
            log("listening")
            while True:
                connection, _ = server.accept()
                if not slots.acquire(blocking=False):
                    connection.close()
                    continue

                def work(c=connection):
                    try:
                        self.answer(c)
                    finally:
                        slots.release()
                threading.Thread(target=work).start()


def parse(line):
    """The request {"op", "run", "attempt"} as a tuple. Anything else is refused."""
    try:
        request = json.loads(line)
        operation, run, attempt = request["op"], request["run"], request["attempt"]
    except (ValueError, KeyError, TypeError):
        raise Refused("malformed request") from None
    if (operation not in ("pick", "colab") or type(run) is not int or not 0 < run < 10**15
            or type(attempt) is not int or not 0 < attempt < 1000):
        raise Refused("malformed request")
    return operation, run, attempt


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("serve", "sweep"):
        sys.exit(__doc__)
    config = Config(os.environ.get("AIG_DISPATCH_CONFIG",
                                   os.path.expanduser("~/.config/aig-ci/dispatch.ini")))
    dispatcher = Dispatcher(config)
    if sys.argv[1] == "serve":
        dispatcher.serve()
        return 0
    try:
        return 0 if dispatcher.sweep() else 1
    except colab.ColabError as error:
        log(f"sweep: cannot list the runtimes: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
