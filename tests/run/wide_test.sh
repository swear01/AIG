#!/usr/bin/env bash
set -eu
binary=$1
probe=$(dirname "$(realpath "$0")")/sandbox.sh
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
# Include a non-canonical chain. Its balanced form saves a level.
{
  echo 'aag 51 48 0 1 3'
  seq 2 2 96
  printf '102\n98 2 4\n100 98 6\n102 100 8\n'
} >chain.aag
sandbox=$(bash "$probe" "$binary" chain.aag)
run() { "$binary" run ${sandbox:+"$sandbox"} "$@"; }
if [[ $2 == gpu ]]; then
  command -v "${AIG_ABC:-abc}" >/dev/null || exit 77
  cat >balance.cpp <<'CPP'
#include <aig/flow.hpp>
AIG_FLOW(reduce) {
  flow.keep(flow.worker(flow.seed).run(flow.starts()[0],"balance"));
}
CPP
  for cmd in balance balance.cpp; do
    run "$cmd" chain.aag --gpu --out "$cmd.out"
    grep -q '"device":"gpu"' "$cmd.out/summary.json"
    grep -q '"depth":2,"ands":3,.*"verified":true' "$cmd.out/summary.json"
    test -f "$cmd.out/d2.aig"
  done
  exit 0
fi
if [[ $2 == proof ]]; then
  command -v "${AIG_ABC:-abc}" >/dev/null || exit 77
  run balance chain.aag --cpu --out proven
  grep -q '"depth":2,"ands":3,.*"verified":true' proven/summary.json
  test -f proven/d2.aig
  # A 128-bit barrel shifter. The default SAT-only conflict budget
  # runs out on the rewritten graph; FRAIG + SAT resolves the miter.
  awk '
  function gate(a,b) {
      n += 2
      gates = gates n " " a " " b "\n"
      return n
  }
  BEGIN {
      inputs = 135
      n = 2 * inputs
      for (i=0; i<128; i++) x[i] = 2*i + 2
      for (step=1; step<128; step*=2) {
          s = 256 + 2 * ++level
          for (i=0; i<128; i++) {
              a = gate(s+1, x[i])
              if (i+step < 128) x[i] = gate(a+1, gate(s, x[i+step])+1)+1
              else x[i] = a
          }
      }
      print "aag", n/2, inputs, 0, 128, n/2-inputs
      for (i=1; i<=inputs; i++) print 2*i
      for (i=0; i<128; i++) print x[i]
      printf "%s", gates
  }
  ' >shift.aag
  run 'rewrite -z; resub -K 8' shift.aag --cpu --out shift
  test ! -e shift/unproven
  grep -q '"proof_verified":1' shift/summary.json
  grep -q '"proof_seconds":' shift/summary.json
  # A one-row discrepancy passes the random screen but not SAT.
  {
    echo 'aag 48 48 0 1 0'
    seq 2 2 96
    echo 0
  } >zero.aag
  cat >rare.cpp <<'CPP'
#include <aig/flow.hpp>
AIG_FLOW(rare) {
  aig::Builder b(48);
  unsigned x=b.input(0);
  for(unsigned i=1;i<48;i++) x=b.gate(x,b.input(i)^(i%2));
  b.outputs={x};
  flow.keep(b.build());
}
CPP
  if run rare.cpp zero.aag --out wrong 2>err; then exit 1; fi
  grep -q 'SAT.*differs' err
  test ! -e wrong/d47.aig
  test ! -e wrong/unproven
  exit 0
fi

# A failed proof must not displace the proven reference or enter results.
export AIG_ABC=/bin/false
run balance chain.aag --cpu --out unknown
grep -q '"results":\[{"depth":3,.*"verified":true}\],"unproven":\[{"depth":2,.*"verified":false,"reason":"abc_failed"}' unknown/summary.json
test -f unknown/d3.aig
test -f unknown/unproven/d2-0.aig
test ! -e unknown/d2.aig
if run balance chain.aag --out unknown 2>err; then exit 1; fi
grep -q 'already' err
for cause in abc_missing undecided; do
  if [[ $cause == abc_missing ]]; then export AIG_ABC="$work/missing"; else export AIG_ABC=/bin/true; fi
  run balance chain.aag --cpu --out "$cause"
  grep -q '"verified":false,"reason":"'"$cause"'"' "$cause/summary.json"
  test ! -e "$cause/d2.aig"
done
for cmd in search fraig; do
  if run "$cmd" chain.aag --cpu --out "$cmd" 2>err; then exit 1; fi
  grep -q '20 inputs' err
done
cat >small.cpp <<'CPP'
#include <aig/flow.hpp>
AIG_FLOW(small) { flow.worker(1).load(flow.starts()[0]); }
CPP
if run small.cpp chain.aag --cpu --out small 2>err; then exit 1; fi
grep -q '20 inputs' err

cat >two.cpp <<'CPP'
#include <aig/flow.hpp>
AIG_FLOW(two) {
  flow.keep(flow.starts()[0]);
  flow.epoch();
  flow.keep(flow.worker(1).run(flow.starts()[0],"balance"));
  abort();
}
CPP
if run two.cpp chain.aag --epochs 2 --cpu --out aborted 2>err; then exit 1; fi
grep -q 'signal' err
test ! -e aborted/unproven
