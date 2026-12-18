#!/usr/bin/env python3
"""A stand-in for `aig` that speaks the same line protocol, for driver tests.

Each successful optimization command removes 10% of the ANDs (rounded down)
and `balance` lowers depth by one.  Special commands: `rewrite --hang` never
answers, `rewrite --crash` exits, `--partial` changes the graph, prints
`committed rewrite ...` and then an error (a named flow failing part-way);
`--silent-partial` changes it without the `committed` line, which breaks the protocol.  `--max-depth N` below the current depth is
an error, as in the engine.  `stats` reports `last_ms` (the previous command
takes 1.5 ms).  Checkpoints are full copies here; `checkpoints` prints the
engine's format and charges each one 8 bytes per AND, plus `live` for the
current graph.  FAKE_AIG_NO_CHECKPOINTS=1 mimics an engine without them.
FAKE_AIG_RESYN2RS_FAIL_AFTER=N makes `resyn2rs` commit its first N steps (each printed as
`committed <command line>` before the error) and then fail.  Tokens follow the CLI: a
double-quoted token loses its quotes, with no escapes.  Checkpoint names are [A-Za-z0-9_.-]+, not starting with "-".
"""

from itertools import islice
import json
import os
import re
import sys

from aigdriver import OPT_COMMANDS

has_checkpoints = os.environ.get("FAKE_AIG_NO_CHECKPOINTS") != "1"
g = None
cps = {}
LAST_MS = 1.5
FAIL_AFTER = os.environ.get("FAKE_AIG_RESYN2RS_FAIL_AFTER")


def out(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()


def tokens(line):
    return [x[1:-1] if len(x) >= 2 and x[0] == x[-1] == '"' else x for x in re.findall(r'"[^"]*"|\S+', line)]


def step(c):
    g["ands"] -= g["ands"] // 10
    if c in ("balance", "b"):
        g["depth"] = max(1, g["depth"] - 1)


def resyn2rs_steps(fixed):
    # The caller advances the fake graph between steps.
    yield "balance"
    before = g["ands"]
    yield f"resub -K 6 -N 2 -F {fixed if fixed is not None else 2}"
    after = g["ands"]
    yield "rewrite"
    levels = fixed if fixed is not None else (3 if before - after > after - g["ands"] else 2)
    yield "refactor"
    yield "balance"
    yield f"resub -K 8 -N 2 -F {levels}"
    yield "rewrite -z"
    yield f"resub -K 10 -N 2 -F {levels}"
    yield "balance"
    yield "refactor -z"
    yield f"resub -K 12 -N 2 -F {levels}"
    yield "rewrite -z"
    yield "balance"


for line in sys.stdin:
    t = tokens(line)
    if not t:
        continue
    c = t[0]
    if c in ("checkpoint", "restore", "discard", "checkpoints") and not has_checkpoints:
        out(f"error: unknown command '{c}'")
    elif c == "read":
        try:
            with open(t[1]) as f:
                txt = f.read()
            g = json.loads(txt) if txt.startswith("{") else {"ands": 1000, "depth": 20}
            cps.clear()
            out("ok")
        except OSError as e:
            out(f"error: {e}")
    elif c in ("checkpoint", "restore", "discard") and (len(t) < 2 or not re.fullmatch(r"[A-Za-z0-9_.][A-Za-z0-9_.\-]*", t[1])):
        out("error: invalid checkpoint name")
    elif c == "checkpoints":
        total = 0
        for name, cp in cps.items():
            live = cp == g
            b = 0 if live else 8 * cp["ands"]
            total += b
            out(f"checkpoint name={name} ands={cp['ands']} depth={cp['depth']} bytes={b} "
                f"storage={'live' if live else 'full'}")
        out(f"checkpoints count={len(cps)} bytes={total} graph_bytes={8 * g['ands'] if g else 0}")
        out("ok")
    elif g is None:
        out("error: no graph loaded")
    elif c == "stats":
        out(f"ands={g['ands']} depth={g['depth']} pis=3 pos=2 last_ms={LAST_MS:.3f}")
        out("ok")
    elif c == "write":
        with open(t[1], "w") as f:
            json.dump(g, f)
        out("ok")
    elif c == "checkpoint":
        cps[t[1]] = dict(g)
        out("ok")
    elif c in ("restore", "discard"):
        if t[1] not in cps:
            out(f"error: no checkpoint named '{t[1]}'")
        elif c == "restore":
            g = dict(cps[t[1]])
            out("ok")
        else:
            del cps[t[1]]
            out("ok")
    elif c in OPT_COMMANDS:
        if "--crash" in t:
            sys.exit(3)
        if "--hang" in t:
            continue
        if "--max-depth" in t and int(t[t.index("--max-depth") + 1]) < g["depth"]:
            out(f"error: --max-depth {t[t.index('--max-depth') + 1]} is below the current depth {g['depth']}")
            continue
        if c == "resyn2rs" and FAIL_AFTER is not None:
            fixed = None
            if "-F" in t:
                i = t.index("-F") + 1
                if i >= len(t) or not re.fullmatch(r"[0-9]", t[i]):
                    out("error: expected -F 0 to 9")
                    continue
                fixed = int(t[i])
            for sc in islice(resyn2rs_steps(fixed), int(FAIL_AFTER)):
                md = t[t.index("--max-depth") + 1] if "--max-depth" in t else str(g["depth"])
                step(sc.split()[0])
                out(f"committed {sc} --max-depth {md}")
            out("error: resub failed")
            continue
        if "--partial" in t:  # a named flow whose later step fails keeps the finished steps
            step(c)
            out(f"committed rewrite --max-depth {t[t.index('--max-depth') + 1]}")
            out("error: a later step failed")
            continue
        if "--silent-partial" in t:  # breaks the protocol: changes the graph but names no step
            step(c)
            out("error: a later step failed")
            continue
        step(c)
        out("ok")
    else:
        out(f"error: unknown command '{c}'")
