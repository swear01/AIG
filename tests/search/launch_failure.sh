#!/usr/bin/env bash
# Two 256 MiB stacks cannot fit. The first worker must not wait for a
# missing peer; the CLI must still write the validated initial front.
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if (
  ulimit -s 262144
  ulimit -v 450560
  exec "$1" --threads 2 --epochs 1 --epoch-ms 1 --out "$work" "$2/and2.aig"
) >"$work/out" 2>"$work/err"; then
  echo "thread creation unexpectedly succeeded" >&2
  exit 1
fi
cat "$work/err"
grep -qx '1 1 1.aig' "$work/out"
grep -q 'saved 1' "$work/err"
cmp "$2/and2.aig" "$work/1.aig"
