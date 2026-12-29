#!/usr/bin/env bash
# A worker's stack alone exceeds the address-space limit. A failed
# launch must not strand peers or lose the verified input.
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if (
  ulimit -s 262144
  exec "$1" run search --threads 2 --epochs 1 --epoch-ms 1 --memory-mib 200 \
    --out "$work" "$2"
); then
  echo "thread creation unexpectedly succeeded" >&2
  exit 1
fi
grep -q '"status":"error"' "$work/summary.json"
grep -q '"verified":true' "$work/summary.json"
cmp "$2" "$work/d1.aig"
