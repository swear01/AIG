#!/usr/bin/env python3
"""A stand-in for `aig` that speaks the same line protocol, for driver tests.

Each successful optimization command removes 10% of the ANDs (rounded down)
and `balance` lowers depth by one.  Special commands: `rewrite --hang` never
answers, `rewrite --crash` exits, `--partial` changes the graph and then
reports an error (a named flow failing part-way).  `--max-depth N` below the current depth is
an error, as in the engine.  `stats` reports `last_ms` (the previous command
takes 1.5 ms).  Checkpoints are full copies here; `checkpoints` prints the
engine's format and charges each one 8 bytes per AND, plus `live` for the
current graph.  FAKE_AIG_NO_CHECKPOINTS=1 mimics an engine without them.
"""

import json
import os
import sys

from aigdriver import OPT_COMMANDS

has_checkpoints = os.environ.get("FAKE_AIG_NO_CHECKPOINTS") != "1"
g = None
cps = {}
LAST_MS = 1.5


def out(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    t = line.split()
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
        g["ands"] -= g["ands"] // 10
        if "--partial" in t:  # a named flow whose later step fails keeps the finished steps
            out("error: a later step failed")
            continue
        if c in ("balance", "b"):
            g["depth"] = max(1, g["depth"] - 1)
        out("ok")
    else:
        out(f"error: unknown command '{c}'")
