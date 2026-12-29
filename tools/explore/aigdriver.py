"""Driver for one interactive `aig` process.

Each command is written to the process's stdin; the driver reads stdout up to
the end marker (`ok` or `error: ...`).  Every graph-changing command is
followed by `stats`, timed, logged to a JSONL trace and appended to the
current flow, so any state the driver has seen can be replayed as a plain
stdin command stream.

GPU commands run under an flock on a shared lock file, taken per command, so
a long exploration does not block other users of the GPU between commands.

Checkpoints are the engine's own `checkpoint`/`restore`/`discard` commands:
they are delta or full records on the device (`storage=delta|full|live`).
`checkpoints` reports what they cost, and the driver passes that on.  Per-step
time is the engine's `last_ms`, so lock waits and pipe latency are excluded.
"""

from __future__ import annotations

import codecs
import fcntl
import json
import os
import re
import select
import subprocess
import time
from dataclasses import dataclass, field

# Commands that change the graph and may appear in an exploration flow.
OPT_COMMANDS = {"balance", "b", "rewrite", "restructure", "refactor", "dcrefactor", "resub", "rewire",
                "fraig", "resyn2rs", "kick3", "qualrs", "depthrs", "cleanrs", "polish"}
_TOKEN = re.compile(r"^[A-Za-z0-9_.\-]+$")
# One grammar for checkpoint names, the same as the CLI's.
_NAME = re.compile(r"[A-Za-z0-9_.][A-Za-z0-9_.\-]*")  # no leading "-": it would parse as an option
_STATS = re.compile(r"ands=(\d+) depth=(\d+) pis=(\d+) pos=(\d+) last_ms=([0-9.eE+\-]+)")
_CP_LINE = re.compile(r"^checkpoint name=(\S+) ands=(\d+) depth=(\d+) bytes=(\d+) storage=(\w+)$")
_CP_TOTAL = re.compile(r"^checkpoints count=(\d+) bytes=(\d+) graph_bytes=(\d+)$")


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
    last_ms: float  # engine time of the command before this `stats`

    @classmethod
    def parse(cls, line: str) -> "Stats":
        m = _STATS.search(line)
        if not m:
            raise AigCrash(f"unparsable stats line (an engine without last_ms?): {line!r}")
        return cls(*(int(m.group(i)) for i in range(1, 5)), last_ms=float(m.group(5)))

    def short(self) -> str:
        return f"ands={self.ands} depth={self.depth}"


@dataclass
class CheckpointUsage:
    """The engine's `checkpoints` listing: per-name record sizes and the total."""

    names: dict[str, tuple[int, str]]  # name -> (bytes, storage: live|delta|full)
    total_bytes: int  # includes unnamed versions still needed to rebuild named ones
    graph_bytes: int  # one full copy of the current graph

    @classmethod
    def parse(cls, lines: list[str]) -> "CheckpointUsage":
        names = {}
        for line in lines[:-1] if lines else []:
            m = _CP_LINE.match(line)
            if not m:
                raise AigCrash(f"unparsable checkpoints line: {line!r}")
            names[m.group(1)] = (int(m.group(4)), m.group(5))
        m = _CP_TOTAL.match(lines[-1]) if lines else None
        if not m or int(m.group(1)) != len(names):
            raise AigCrash(f"unparsable checkpoints total: {lines[-1:]!r}")
        return cls(names, int(m.group(2)), int(m.group(3)))

    def short(self) -> str:
        ratio = self.total_bytes / self.graph_bytes if self.graph_bytes else 0.0
        return (f"checkpoint memory {_mb(self.total_bytes)} for {len(self.names)} checkpoint{'' if len(self.names) == 1 else 's'} "
                f"({ratio:.2f}x one graph copy of {_mb(self.graph_bytes)})")


def _mb(b: int) -> str:
    return f"{b / 1e6:.2f} MB"


@dataclass
class Reply:
    ok: bool
    lines: list[str]
    error: str | None
    wall_ms: float
    lock_wait_ms: float
    committed: list[str] = field(default_factory=list)  # `committed <cmd>` lines of a failed command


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
    """Append `--max-depth cap` unless the command sets one; an explicit one above `cap` is rejected."""
    toks = validate_command(cmd)
    if "--max-depth" in toks:
        i = toks.index("--max-depth")
        try:
            val = int(toks[i + 1])
        except (IndexError, ValueError):
            raise ValueError("--max-depth needs an integer") from None
        if cap is not None and val > cap:
            raise ValueError(f"--max-depth {val} is above the depth cap {cap}")
    elif cap is not None:
        toks += ["--max-depth", str(cap)]
    return " ".join(toks)


def fmt_path(path: str) -> str:
    """A path as one CLI token.  The CLI strips double quotes and has no escapes, so quote paths
    with whitespace and reject what cannot be quoted.  Used for live commands and replay scripts."""
    if '"' in path or "\n" in path or "\r" in path or not path:
        raise ValueError(f"unsupported path {path!r}: empty, or contains a double quote or newline")
    return f'"{path}"' if any(c.isspace() for c in path) else path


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
        # EOF lets the interactive engine finish pending work. A final
        # flush failure must still be visible to replay via returncode.
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.kill()
        finally:
            self.proc.stdout.close()


@dataclass
class Checkpoint:
    name: str
    flow: list[str]
    stats: Stats


@dataclass
class Session:
    """An exploration session on one input graph.

    `flow` is the list of optimization commands that leads from the input to
    the current graph; checkpoints remember their flow, so a restore keeps it
    consistent.  `engine_ms` sums the engine's `last_ms` of optimization
    commands only.  `peak_checkpoint_bytes` is the largest checkpoint total seen.
    """

    binary: str
    graph: str
    depth_cap: int | None = None
    trace_path: str | None = None
    lock_path: str | None = "/tmp/aig-ge-gpu.lock"
    timeout_s: float = 180.0
    proc: AigProcess = field(init=False)
    flow: list[str] = field(default_factory=list)
    checkpoints: dict[str, Checkpoint] = field(default_factory=dict)
    engine_ms: float = 0.0
    peak_checkpoint_bytes: int = 0
    usage: CheckpointUsage | None = None
    stats: Stats | None = None
    seq: int = 0

    def __post_init__(self):
        argv = [self.binary]
        self._trace = None
        self.proc = AigProcess(argv, self.lock_path, self.timeout_s)
        try:
            self._start()
        except BaseException:
            self.close()
            raise

    def _start(self):
        self._trace = open(self.trace_path, "a", encoding="utf-8") if self.trace_path else None
        r = self.proc.send(f"read {fmt_path(self.graph)}")
        if not r.ok:
            raise AigError(f"read failed: {r.error}")
        try:
            self.checkpoint_usage()
        except AigError as e:
            raise AigError(f"the engine has no checkpoint commands ({e}); rebuild aig") from e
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
               "engine_ms_total": round(self.engine_ms, 3), "flow_len": len(self.flow),
               "checkpoint_bytes": self.usage.total_bytes if self.usage else None, **extra}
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
        self.engine_ms += st.last_ms
        if not r.ok:
            # A composite command (resyn2rs, a named flow) that fails after committing steps lists
            # each as `committed <cmd>` before the error; record them as if run one by one.
            for l in r.lines:
                if l.startswith("committed "):
                    step = l[len("committed "):].strip()
                    try:
                        validate_command(step)
                    except ValueError as e:
                        self.kill_on_bad_commit(l, e)
                    r.committed.append(step)
        changed = (st.ands, st.depth) != (self.stats.ands, self.stats.depth)
        if r.ok:
            self.flow.append(line)
            self.stats = st
        elif r.committed:
            self.flow += r.committed
            self.stats = st
        elif changed:
            # The engine names every step it keeps before an error. A change it does not name
            # cannot be replayed, so the flow would no longer lead to the graph.
            self.proc.kill()
            raise AigCrash(f"{line!r} failed but changed the graph without listing committed steps")
        if (r.ok or r.committed) and self.checkpoints:  # a pass turns the previous graph into a delta record
            self.checkpoint_usage()
        self.log("opt", line, r, st, engine_cmd_ms=round(st.last_ms, 3), committed=len(r.committed))
        return r, st

    def kill_on_bad_commit(self, line: str, err: Exception):
        self.proc.kill()
        raise AigCrash(f"unparsable committed line {line!r}: {err}")

    def checkpoint_usage(self) -> CheckpointUsage:
        """Ask the engine what the checkpoints cost now; also kept in `self.usage`."""
        r = self.proc.send("checkpoints", locked=False)  # host-side metadata only
        if not r.ok:
            raise AigError(r.error)
        self.usage = CheckpointUsage.parse(r.lines)
        self.peak_checkpoint_bytes = max(self.peak_checkpoint_bytes, self.usage.total_bytes)
        return self.usage

    def checkpoint(self, name: str) -> Checkpoint:
        if not _NAME.fullmatch(name):
            raise ValueError("checkpoint names: one or more of [A-Za-z0-9_.-], not starting with -")
        r = self.proc.send(f"checkpoint {name}")
        if not r.ok:
            raise AigError(r.error)
        cp = Checkpoint(name, list(self.flow), self.stats)
        self.checkpoints[name] = cp
        self.checkpoint_usage()
        self.log("checkpoint", name, r, self.stats)
        return cp

    def restore(self, name: str) -> Stats:
        cp = self.checkpoints.get(name)
        if cp is None:
            raise ValueError(f"no checkpoint {name!r}; have {sorted(self.checkpoints)}")
        r = self.proc.send(f"restore {name}")
        if not r.ok:
            raise AigError(r.error)
        self.stats = self.read_stats()
        self.flow = list(cp.flow)
        self.checkpoint_usage()
        self.log("restore", name, r, self.stats)
        return self.stats

    def discard(self, name: str):
        if name not in self.checkpoints:
            raise ValueError(f"no checkpoint {name!r}")
        r = self.proc.send(f"discard {name}")
        if not r.ok:
            raise AigError(r.error)
        del self.checkpoints[name]
        self.checkpoint_usage()
        self.log("discard", name, r, None)

    def write(self, path: str):
        r = self.proc.send(f"write {fmt_path(path)}")
        if not r.ok:
            raise AigError(r.error)
        self.log("write", path, r, self.stats)

    def close(self):
        self.proc.close()
        if self._trace:
            self._trace.close()


def flow_script(graph: str, flow: list[str], out: str | None = None) -> str:
    """A plain stdin command stream that replays `flow` on `graph`."""
    lines = [f"read {fmt_path(graph)}"] + flow + ["stats"]
    if out:
        lines.append(f"write {fmt_path(out)}")
    return "\n".join(lines) + "\n"


def replay(binary: str, graph: str, flow: list[str], out: str | None, lock_path: str | None,
           timeout_s: float = 600.0, workdir: str | None = None) -> dict:
    """Replay interactively, stopping before write if any step fails."""
    script = flow_script(graph, flow, out)
    with GpuLock(lock_path):
        t = time.monotonic()
        proc = AigProcess([binary])
        try:
            stats = None
            for line in script.splitlines():
                proc.timeout_s = timeout_s - (time.monotonic() - t)
                if proc.timeout_s <= 0:
                    raise AigError(f"replay timed out after {timeout_s} s")
                reply = proc.send(line, locked=False)
                if not reply.ok:
                    raise AigError(f"replay failed at {line}: {reply.error}")
                if line == "stats":
                    stats = Stats.parse(reply.lines[-1])
        except AigCrash as e:
            raise AigError(f"replay failed: {e}") from e
        finally:
            proc.close()
        if proc.proc.returncode or stats is None:
            raise AigError(f"replay failed (exit {proc.proc.returncode})")
        return {"ands": stats.ands, "depth": stats.depth,
                "wall_s": round(time.monotonic() - t, 3), "script": script}
