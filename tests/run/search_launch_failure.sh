#!/usr/bin/env bash
# A worker's stack alone exceeds the address-space limit. A failed
# launch must not strand peers or lose the verified input.
set -eu
sandbox=$(bash "$(dirname "$0")/sandbox.sh" "$1" "$2")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if (
  ulimit -s 262144
  exec "$1" run search ${sandbox:+"$sandbox"} --threads 2 --epochs 1 --epoch-ms 1 --memory-mib 240 \
    --out "$work" "$2"
); then
  echo "thread creation unexpectedly succeeded" >&2
  exit 1
fi
grep -q '"status":"error"' "$work/summary.json"
grep -q '"verified":true' "$work/summary.json"
cmp "$2" "$work/d1.aig"

# An inherited address-space limit matters even when --memory-mib is larger.
if (
  ulimit -v 262144
  exec "$1" run search ${sandbox:+"$sandbox"} --threads 3 --epochs 1 --epoch-ms 1 --out "$work/limited" "$2"
) 2>"$work/preflight"; then
  echo "accepted a search over the memory budget" >&2
  exit 1
fi
grep -q 'memory.*3 threads' "$work/preflight"
test ! -e "$work/limited/d1.aig"
