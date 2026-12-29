#!/usr/bin/env bash
# aig-search on a fixture: output files, repeatability and errors.
set -euo pipefail
binary=$1 fixtures=$2
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for run in 1 2; do
  "$binary" --out "$work/$run" --epochs 2 --epoch-ms 20 --threads 2 --seed 3 --set patience=50 \
    "$fixtures/shared_dup.aag" "$fixtures/shared_dup.aig" >"$work/$run.txt" 2>"$work/$run.err"
  grep -Eq "^epochs .* rejected_passes 0$" "$work/$run.err"
done
cmp "$work/1.txt" "$work/2.txt"
while read -r depth ands file; do
  [[ $file == "$depth.aig" && $ands =~ ^[0-9]+$ ]]
  cmp "$work/1/$file" "$work/2/$file"
done <"$work/1.txt"
[[ -s $work/1.txt ]]
"$binary" --settings | grep -qx 'cut_leaves=10'
for bad in "--epochs x" "--cpu inf" "--epochs 1 --epoch-ms inf" "--set nope=1" "--set patience" "--bogus" "--epochs 1 $work/none.aig"; do
  # shellcheck disable=SC2086
  if "$binary" --out "$work/bad" $bad "$fixtures/and2.aig" >/dev/null 2>&1; then
    echo "accepted: $bad" >&2
    exit 1
  fi
done

# Under a tight address-space budget, refuse before launching three workers.
if (ulimit -v 262144; exec "$binary" --out "$work/limited" --threads 3 --epochs 1 \
      --epoch-ms 1 "$fixtures/and2.aig") 2>"$work/memory.err"; then
  echo "accepted a search over the memory budget" >&2
  exit 1
fi
grep -q 'memory.*3 threads' "$work/memory.err"
[[ ! -e "$work/limited" ]]
