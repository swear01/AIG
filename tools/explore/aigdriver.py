"""Driver for one interactive `aig` process.

Each command is written to the process's stdin; the driver reads stdout up to
the end marker (`ok` or `error: ...`).  Every graph-changing command is
followed by `stats`, timed, logged to a JSONL trace and appended to the
current flow, so any state the driver has seen can be replayed as a plain
`aig -f` script.

GPU commands run under an flock on a shared lock file, taken per command, so
a long exploration does not block other users of the GPU between commands.

Checkpoints use the engine's `checkpoint`/`restore`/`discard` commands when
the binary has them.  Otherwise the driver falls back to writing the graph to
a scratch directory and reading it back (TEMPORARY until the native commands
land; a re-read graph is renumbered, so a replayed flow can differ slightly
from the state the explorer saw).
"""

from __future__ import annotations

import codecs
import fcntl
import json
import os
import re
import select
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

# Commands that change the graph and may appear in an exploration flow.
OPT_COMMANDS = {"balance", "b", "rewrite", "refactor", "resub", "fraig", "resyn2rs"}
_TOKEN = re.compile(r"^[A-Za-z0-9_.\-]+$")
_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,32}$")
_STATS = re.compile(r"ands=(\d+) depth=(\d+) pis=(\d+) pos=(\d+)(?: last_ms=([0-9.eE+\-]+))?")


class AigError(Exception):
    """The engine answered `error: ...`."""


class AigCrash(Exception):
    """The process died, hung past its timeout, or printed garbage."""


@dataclass
class Stats:
    ands: int
    depth: int
    pis: int
    pos: int
    last_ms: float | None = None

    @classmethod
    def parse(cls, line: str) -> "Stats":
        m = _STATS.search(line)
        if not m:
            raise AigCrash(f"unparsable stats line: {line!r}")
        last = float(m.group(5)) if m.group(5) is not None else None
        return cls(*(int(m.group(i)) for i in range(1, 5)), last_ms=last)

    def short(self) -> str:
        return f"ands={self.ands} depth={self.depth}"


@dataclass
class Reply:
    ok: bool
    lines: list[str]
    error: str | None
    wall_ms: float
    lock_wait_ms: float


def validate_command(cmd: str) -> list[str]:
    """Split an optimization command and reject anything outside the allowlist."""
    if "\n" in cmd or "\r" in cmd or "#" in cmd:
        raise ValueError("one command per call, no comments")
    toks = cmd.split()
    if not toks:
        raise ValueError("empty command")
    if toks[0] not in OPT_COMMANDS:
        raise ValueError(f"unknown or disallowed command {toks[0]!r}; allowed: {sorted(OPT_COMMANDS)}")
    for t in toks:
        if not _TOKEN.match(t):
            raise ValueError(f"bad token {t!r}")
    return toks


def with_depth_cap(cmd: str, cap: int | None) -> str:
    """Append `--max-depth cap` unless the command already sets one."""
    toks = validate_command(cmd)
    if cap is not None and "--max-depth" not in toks:
        toks += ["--max-depth", str(cap)]
    return " ".join(toks)


class GpuLock:
    def __init__(self, path: str | None):
        self.path = path
        self.fd = None

    def __enter__(self):
        if self.path:
            self.fd = os.open(self.path, os.O_RDONLY | os.O_CREAT, 0o666)  # flock needs no write access
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX)
            except BaseException:
                os.close(self.fd)
                self.fd = None
                raise
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None


class AigProcess:
    """Low-level line protocol; knows nothing about flows."""

    def __init__(self, argv: list[str], lock_path: str | None = None, timeout_s: float = 180.0):
        self.argv = argv
        self.lock_path = lock_path
        self.timeout_s = timeout_s
        # Binary pipes: stdout is read with os.read and decoded incrementally, never through a
        # buffered text wrapper.
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, bufsize=0)
        self._buf = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def _readline(self, deadline: float) -> str:
        fd = self.proc.stdout.fileno()
        while "\n" not in self._buf:
            left = deadline - time.monotonic()
            if left <= 0:
                raise AigCrash("timeout")
            r, _, _ = select.select([fd], [], [], left)
            if not r:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                raise AigCrash(f"aig exited (status {self.proc.poll()})")
            self._buf += self._decoder.decode(chunk)
        line, self._buf = self._buf.split("\n", 1)
        return line.rstrip("\r")

    def send(self, line: str, locked: bool = True) -> Reply:
        if self.proc.poll() is not None:
            raise AigCrash(f"aig exited (status {self.proc.returncode})")
        t0 = time.perf_counter()
        with GpuLock(self.lock_path if locked else None):
            t1 = time.perf_counter()
            try:
                self.proc.stdin.write((line + "\n").encode())
            except OSError as e:
                raise AigCrash("aig stdin closed") from e
            deadline = time.monotonic() + self.timeout_s
            out = []
            try:
                while True:
                    l = self._readline(deadline)
                    if l == "ok":
                        err = None
                        break
                    if l.startswith("error:"):
                        err = l[len("error:"):].strip()
                        break
                    out.append(l)
            except AigCrash:
                self.kill()
                raise
            t2 = time.perf_counter()
        return Reply(err is None, out, err, (t2 - t1) * 1e3, (t1 - t0) * 1e3)

    def kill(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.kill()


@dataclass
class Checkpoint:
    name: str
    flow: list[str]
    stats: Stats
    file: str | None = None  # fallback only


@dataclass
class Session:
    """An exploration session on one input graph.

    `flow` is the list of optimization commands that leads from the input to
    the current graph; checkpoints remember their flow, so a restore keeps it
    consistent.  `engine_ms` sums the time of optimization commands only.
    """

    binary: str
    graph: str
    depth_cap: int | None = None
    trace_path: str | None = None
    lock_path: str | None = "/tmp/aig-ge-gpu.lock"
    backend: str = "gpu"
    timeout_s: float = 180.0
    scratch: str | None = None
    proc: AigProcess = field(init=False)
    flow: list[str] = field(default_factory=list)
    checkpoints: dict[str, Checkpoint] = field(default_factory=dict)
    engine_ms: float = 0.0
    native_checkpoints: bool = False
    stats: Stats | None = None
    seq: int = 0

    def __post_init__(self):
        argv = [self.binary] + (["--backend", self.backend] if self.backend else [])
        self._trace = None
        self.proc = AigProcess(argv, self.lock_path, self.timeout_s)
        try:
            self._start()
        except BaseException:
            self.close()
            raise

    def _start(self):
        self._trace = open(self.trace_path, "a", encoding="utf-8") if self.trace_path else None
        r = self.proc.send(f"read {self.graph}")
        if not r.ok:
            raise AigError(f"read failed: {r.error}")
        probe = self.proc.send("checkpoints", locked=False)
        self.native_checkpoints = probe.ok or "unknown command" not in (probe.error or "")
        if not self.native_checkpoints:
            self.scratch = self.scratch or tempfile.mkdtemp(
                prefix="aig-explore-", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        self.stats = self.read_stats()
        self.input_stats = self.stats
        self.log("read", self.graph, r, self.stats)

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc):
        self.close()

    # -- logging ---------------------------------------------------------
    def log(self, kind: str, cmd: str, r: Reply | None, st: Stats | None, **extra):
        self.seq += 1
        if not self._trace:
            return
        rec = {"seq": self.seq, "time": round(time.time(), 3), "kind": kind, "cmd": cmd,
               "ok": None if r is None else r.ok, "error": None if r is None else r.error,
               "ms": None if r is None else round(r.wall_ms, 3),
               "lock_wait_ms": None if r is None else round(r.lock_wait_ms, 3),
               "ands": st.ands if st else None, "depth": st.depth if st else None,
               "engine_ms_total": round(self.engine_ms, 3), "flow_len": len(self.flow), **extra}
        if kind in ("opt", "restore"):
            rec["flow"] = list(self.flow)
        self._trace.write(json.dumps(rec) + "\n")
        self._trace.flush()

    # -- primitives ------------------------------------------------------
    def read_stats(self) -> Stats:
        r = self.proc.send("stats", locked=False)
        if not r.ok or not r.lines:
            raise AigCrash(f"stats failed: {r.error}")
        return Stats.parse(r.lines[-1])

    def run(self, cmd: str) -> tuple[Reply, Stats]:
        """Run one optimization command (depth cap appended if missing)."""
        line = with_depth_cap(cmd, self.depth_cap)
        r = self.proc.send(line)
        st = self.read_stats()
        ms = st.last_ms if (st.last_ms is not None and r.ok) else r.wall_ms
        self.engine_ms += ms
        if r.ok:
            self.flow.append(line)
            self.stats = st
        self.log("opt", line, r, st, engine_cmd_ms=round(ms, 3))
        return r, st

    def checkpoint(self, name: str) -> Checkpoint:
        if not _NAME.match(name):
            raise ValueError("checkpoint names: 1-32 chars of [A-Za-z0-9_-]")
        if self.native_checkpoints:
            r = self.proc.send(f"checkpoint {name}")
            file = None
        else:  # TEMPORARY fallback until native checkpoints land
            file = os.path.join(self.scratch, name + ".aig")
            r = self.proc.send(f"write {file}")
        if not r.ok:
            raise AigError(r.error)
        cp = Checkpoint(name, list(self.flow), self.stats, file)
        self.checkpoints[name] = cp
        self.log("checkpoint", name, r, self.stats)
        return cp

    def restore(self, name: str) -> Stats:
        cp = self.checkpoints.get(name)
        if cp is None:
            raise ValueError(f"no checkpoint {name!r}; have {sorted(self.checkpoints)}")
        if self.native_checkpoints:
            r = self.proc.send(f"restore {name}")
        else:
            r = self.proc.send(f"read {cp.file}")
        if not r.ok:
            raise AigError(r.error)
        self.stats = self.read_stats()
        self.flow = list(cp.flow)
        self.log("restore", name, r, self.stats)
        return self.stats

    def discard(self, name: str):
        cp = self.checkpoints.pop(name, None)
        if cp is None:
            raise ValueError(f"no checkpoint {name!r}")
        if self.native_checkpoints:
            r = self.proc.send(f"discard {name}", locked=False)
            if not r.ok:
                raise AigError(r.error)
        elif cp.file and os.path.exists(cp.file):
            os.remove(cp.file)
        self.log("discard", name, None, None)

    def write(self, path: str):
        r = self.proc.send(f"write {path}")
        if not r.ok:
            raise AigError(r.error)
        self.log("write", path, r, self.stats)

    def close(self):
        self.proc.close()
        if self._trace:
            self._trace.close()
        if self.scratch and not self.native_checkpoints:
            shutil.rmtree(self.scratch, ignore_errors=True)


def flow_script(graph: str, flow: list[str], out: str | None = None) -> str:
    """A plain `aig -f` script that replays `flow` on `graph`."""
    lines = [f"read {graph}"] + flow + ["stats"]
    if out:
        lines.append(f"write {out}")
    return "\n".join(lines) + "\n"


def replay(binary: str, graph: str, flow: list[str], out: str | None, lock_path: str | None,
           backend: str = "gpu", timeout_s: float = 600.0, workdir: str | None = None) -> dict:
    """Replay a flow with `aig -f` in a fresh process; return final stats and wall time."""
    fd, script = tempfile.mkstemp(suffix=".aigs", dir=workdir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(flow_script(graph, flow, out))
        argv = [binary] + (["--backend", backend] if backend else []) + ["-f", script]
        with GpuLock(lock_path):
            t = time.perf_counter()
            try:
                p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
            except subprocess.TimeoutExpired as e:
                raise AigError(f"replay timed out after {timeout_s} s") from e
            wall = time.perf_counter() - t
    finally:
        os.remove(script)
    if p.returncode != 0:
        raise AigError(f"replay failed ({p.returncode}): {p.stdout[-400:]} {p.stderr[-400:]}")
    st = [l for l in p.stdout.splitlines() if l.startswith("ands=")]
    if not st:
        raise AigError("replay output has no stats line")
    s = Stats.parse(st[-1])
    return {"ands": s.ands, "depth": s.depth, "wall_s": round(wall, 3), "script": flow_script(graph, flow, out)}

