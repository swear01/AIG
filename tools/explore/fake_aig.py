#!/usr/bin/env python3
"""A stand-in for `aig` that speaks the same line protocol, for driver tests.

Each successful optimization command removes 10% of the ANDs (rounded down)
and `balance` lowers depth by one.  Special commands: `rewrite --hang` never
answers, `rewrite --crash` exits.  FAKE_AIG_NATIVE=1 enables checkpoint commands.
`--max-depth N` below the current depth is an error, as in the engine.
"""

import json
import os
import sys

native = os.environ.get("FAKE_AIG_NATIVE") == "1"
g = None
cps = {}


def out(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    t = line.split()
    if not t:
        continue
    c = t[0]
    if c == "read":
        try:
            with open(t[1]) as f:
                txt = f.read()
            g = json.loads(txt) if txt.startswith("{") else {"ands": 1000, "depth": 20}
            out("ok")
        except OSError as e:
            out(f"error: {e}")
    elif g is None:
        out(f"error: unknown command '{c}'" if c in ("checkpoint", "checkpoints") and not native
            else "error: no graph loaded")
    elif c == "stats":
        out(f"ands={g['ands']} depth={g['depth']} pis=3 pos=2")
        out("ok")
    elif c == "write":
        with open(t[1], "w") as f:
            json.dump(g, f)
        out("ok")
    elif c in ("checkpoint", "restore", "discard", "checkpoints"):
        if not native:
            out(f"error: unknown command '{c}'")
        elif c == "checkpoint":
            cps[t[1]] = dict(g)
            out("ok")
        elif c == "restore":
            g = dict(cps[t[1]])
            out("ok")
        elif c == "discard":
            cps.pop(t[1])
            out("ok")
        else:
            out(" ".join(cps))
            out("ok")
    elif c in ("balance", "b", "rewrite", "refactor", "resub", "fraig", "resyn2rs"):
        if "--crash" in t:
            sys.exit(3)
        if "--hang" in t:
            continue
        if "--max-depth" in t and int(t[t.index("--max-depth") + 1]) < g["depth"]:
            out(f"error: --max-depth {t[t.index('--max-depth') + 1]} is below the current depth {g['depth']}")
            continue
        g["ands"] -= g["ands"] // 10
        if c in ("balance", "b"):
            g["depth"] = max(1, g["depth"] - 1)
        out("ok")
    else:
        out(f"error: unknown command '{c}'")
