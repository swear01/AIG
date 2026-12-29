"""End-to-end tests. The wire tests intentionally bypass the SDK."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

exe = Path(sys.argv[1]).resolve()
tmp = tempfile.TemporaryDirectory()
os.chdir(tmp.name)
raw = Path("raw.aag")
# The redundant root disappears on cleanup. The SDK must see the original.
raw.write_text("aag 4 2 0 1 2\n2\n4\n8\n6 2 4\n8 6 6\n")
count = 0


def run(*args, source=None, error="", net=raw, out=None, timeout=15):
    global count
    count += 1
    dest = out or Path(str(count))
    if source is not None:
        Path("flow.cpp").write_text('#include <aig/flow.hpp>\n#include <unistd.h>\n'
                                    '#include <sys/socket.h>\nAIG_FLOW(test) {\n' + source + '\n}\n')
        args = ("flow.cpp", *args)
    result = subprocess.run([exe, "run", *args, net, "--out", dest],
                            text=True, capture_output=True, timeout=timeout)
    assert bool(result.returncode) == bool(error), (args, result)
    assert error in result.stderr, result
    if out:
        return
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["status"] == ("error" if error else "ok"), summary
    for item in summary["results"]:
        assert item["verified"] and (dest / item["file"]).is_file()
    return summary


s = run("-c", "resyn2rs")
assert s["device"] == "cpu" and s["settings"]["seconds"] == 60
assert s["results"][0]["ands"] == 1
before = Path("1/summary.json").read_bytes()
run("-c", "balance", error="already", out=Path("1"))
assert before == Path("1/summary.json").read_bytes()
Path("old").mkdir()
Path("old/x.aig").touch()
run("-c", "balance", error="already", out=Path("old"))
run("-c", "rewire", error="CPU")
run("-c", "rewrite -X", error="flag")
run("-c", "balance" + " " * 4096, error="too long")
run("-c", "balance", error="read", net=Path("missing"))
Path("bad").write_text("garbage")
run("-c", "balance", error="read", net=Path("bad"))
for n in [21, 20]:
    Path("big").write_bytes(f"aig {n+1600} {n} 0 1 1600\n2\n".encode() + b"\x02\x00" * 1600)
    run("-c", "balance", "--memory-mib", "128", net=Path("big"),
        error="20 inputs" if n == 21 else "memory")

run(source="""
auto c = flow.starts().at(0);
if(c.ands()!=2) throw std::runtime_error("not original");
auto w=flow.worker(flow.seed);
auto d=w.run(c,"rewrite -z; resub -K 8 -F 2; balance");
w.load(d); w.shrink(2); w.shake(1); w.deepen(1);
flow.keep(w.save());
if(c.ands()!=2) throw std::runtime_error("mutated");
""")
run(source='flow.worker(1).run(flow.starts()[0],"rewrite -X");', error="compile")
run(source='not valid C++;', error="compile")
run(source='aig::text("%05000d", 1);', error="too long")
run(source='aig::Builder b(2); b.outputs={2}; flow.keep(b.build());', error="differs")
run(source='flow.keep(flow.starts()[0]); abort();', error="signal")
run("--seconds", "0.15", source="for(;;) {}", error="time")
run("--cpu-seconds", "0.1", source="for(;;) {}", error="time")
run("--memory-mib", "128", source='std::vector<char> v(300000000);', error="bad_alloc")
run(source="""
if (socket(AF_INET,SOCK_STREAM,0)>=0 || fopen("leak","w")) abort();
flow.keep(flow.starts()[0]);
""")
run(source="""
if(!fork()) { for(;;) pause(); }
flow.keep(flow.starts()[0]);
""", timeout=8)
# Frame header: kind, inputs, ands, outputs. No score or child clock is trusted.
run(source="unsigned hdr[]={1,2,1u<<29,1}; write(3,hdr,sizeof hdr); pause();",
    error="size", timeout=8)
run(source="unsigned msg[]={1,2,0,1,2}; write(3,msg,sizeof msg);", error="differs")
run(source="unsigned msg[]={1,2,0,1,99}; write(3,msg,sizeof msg);", error="invalid")
body = """
flow.keep(flow.starts()[0]);
flow.epoch();
flow.keep(flow.starts()[0]);
"""
for _ in range(2):
    s = run("--epochs", "2", source=body + "abort();", error="signal")
    assert s["settings"]["epochs_done"] == 1 and s["settings"]["received"] == 1
s = run("--epochs", "2", source=body + "flow.epoch();")
assert s["settings"]["epochs_done"] == 2 and s["settings"]["received"] == 2
s = run("--seconds", "0.1", source="usleep(300000); flow.keep(flow.starts()[0]);", error="time")
assert s["settings"]["received"] == 0
