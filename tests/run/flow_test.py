"""End-to-end tests. The wire tests intentionally bypass the SDK."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


exe = Path(sys.argv[1]).resolve()
here = Path(__file__).resolve()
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
    if "background=" in result.stderr:
        pid = int(result.stderr.split("background=")[1].split()[0])
        assert pid > 0 and not Path(f"/proc/{pid}").exists()
    if out:
        return
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["status"] == ("error" if error else "ok"), summary
    for item in summary["results"]:
        assert item["verified"] and (dest / item["file"]).is_file()
    return summary


s = run("resyn2rs")
assert s["device"] == "cpu" and s["settings"]["seconds"] == 60
assert s["results"][0]["ands"] == 1
before = Path("1/summary.json").read_bytes()
run("balance", error="already", out=Path("1"))
assert before == Path("1/summary.json").read_bytes()
Path("old").mkdir()
Path("old/x.aig").touch()
run("balance", error="already", out=Path("old"))
run("rewire", error="CPU")
run("rewrite -X", error="flag")
run("balance" + " " * 4096, error="too long")
run("balance", error="read", net=Path("missing"))
Path("bad").write_text("garbage")
run("balance", error="read", net=Path("bad"))
for n in [21, 20]:
    Path("big").write_bytes(f"aig {n+1600} {n} 0 1 1600\n2\n".encode() + b"\x02\x00" * 1600)
    run("balance", "--memory-mib", "128", net=Path("big"),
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
run("--memory-mib", "384", source='std::vector<char> v(600000000); write(2,v.data(),1);', error="bad_alloc")
run(source="""
if (socket(AF_INET,SOCK_STREAM,0)>=0 || fopen("leak","w")) abort();
flow.keep(flow.starts()[0]);
""")
run(source="""
auto pid=fork();
if(!pid) { for(;;) pause(); }
fprintf(stderr,"background=%d\\n",pid);
flow.keep(flow.starts()[0]);
""", timeout=8)
# Frame header: kind, inputs, ands, outputs. No score or child clock is trusted.
run(source="unsigned hdr[]={1,2,1u<<29,1}; write(3,hdr,sizeof hdr); pause();",
    error="size", timeout=8)
run(source="unsigned msg[]={1,2,0,1,2}; write(3,msg,sizeof msg);", error="differs")
run(source="unsigned msg[]={1,2,0,1,99}; write(3,msg,sizeof msg);", error="invalid")
chain = Path("chain.aag")
chain.write_text("aag 7 4 0 1 3\n2\n4\n6\n8\n14\n10 2 4\n12 10 6\n14 12 8\n")
body = """
flow.keep(flow.starts()[0]);
flow.epoch();
flow.keep(flow.worker(1).run(flow.starts()[0], "balance"));
"""
for _ in range(2):
    s = run("--epochs", "2", net=chain, source=body + "abort();", error="signal")
    assert [x["depth"] for x in s["results"]] == [3]
    assert s["settings"]["epochs_done"] == 1 and s["settings"]["received"] == 1
s = run("--epochs", "2", net=chain, source=body + "flow.epoch();")
assert [x["depth"] for x in s["results"]] == [2]
assert s["settings"]["epochs_done"] == 2 and s["settings"]["received"] == 2
s = run("--seconds", "0.1", source="usleep(300000); flow.keep(flow.starts()[0]);", error="time")
assert s["settings"]["received"] == 0

run("--no-sandbox", source='if(!fopen("permitted","w")) abort();flow.keep(flow.starts()[0]);')
assert Path("permitted").exists()
run("balance", "--gpu", error="GPU")
run("balance", chain, error="differ")
run(source="unsigned hdr[]={1,2,1,1}; write(3,hdr,sizeof hdr);", error="truncated")
run("--seconds", "0.2", source="unsigned hdr[]={1,2,1,1}; write(3,hdr,sizeof hdr);pause();",
    error="time")
run(source='flow.worker(1).run(flow.starts()[0],"rewirte");', error="compile")
run(source='return;', error="did not keep")

# The shared object and the executable each have an inline SDK table pointer.
# Calling a built-in from the shared object must initialize both copies.
demo = here.parents[1] / "gpu/fixtures/iwls_ex277_before_resub.aig"


def circuits(summary):
    return [(item["depth"], (Path(str(count)) / item["file"]).read_bytes())
            for item in summary["results"]]


direct = circuits(run("resyn2rs", net=demo))
plugin = circuits(run(source='flow.keep(flow.worker(flow.seed).run(flow.starts()[0],"resyn2rs"));',
                      net=demo))
assert direct == plugin
epochs = here.parents[2] / "examples/run/epochs.cpp"
args = (epochs, "--seed", "7", "--epochs", "3")
assert circuits(run(*args, net=demo)) == circuits(run(*args, net=demo))

Path("twenty.aag").write_text("aag 20 20 0 1 0\n" + "".join(f"{i*2}\n" for i in range(1, 21)) + "2\n")
run("--cpu", "balance", "--seed", "0", net=Path("twenty.aag"))
run("resub -F 10", error="invalid -F")
run("rewrite; rewire", error="rewire")

run("-c", "balance", error="unknown option", out=Path("removed"))
args = ("search", "--epochs", "3", "--threads", "2", "--seed", "37",
        "--epoch-ms", "5", "--set", "patience=50")
search = run(*args, net=demo)
assert search["settings"]["epochs_done"] == 3
assert search["steps"][0]["threads"] == 2 and search["steps"][0]["settings"]["patience"] == 50
assert circuits(search) == circuits(run(*args, net=demo))
assert run("search", "--cpu-seconds", "0.2", net=demo)["settings"]["worker_cpu_seconds"] >= .18
run("search", "--epochs", "1", "--set", "nope=1", error="unknown setting", out=Path("nope"))
run("balance", "--threads", "2", error="search", out=Path("illegal"))
run("search", "--memory-mib", "128", "--threads", "4", "--epochs", "1", error="memory")
assert "cut_leaves=10" in subprocess.check_output([exe, "run", "search", "--settings"], text=True)
