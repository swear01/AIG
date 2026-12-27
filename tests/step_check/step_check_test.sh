#!/usr/bin/env bash
# step_check.sh and pair_slice: verdicts, exit statuses and errors.
# usage: step_check_test.sh fake|real TOOL_DIR AIGER_FIXTURES
set -euo pipefail
mode=$1 tool=$2 fixtures=$3
if [[ $mode == real ]] && ! command -v -- "${AIG_ABC:-abc}" >/dev/null; then
  echo "skipped: no ABC"
  exit 77
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/tmp" "$work/my files"
export TMPDIR=$work/tmp

# The XOR of the given inputs (out of 10), chained in that order, as ASCII AIGER.
xor_chain() {
  local var=10 left=$((2 * $1)) right input ands=()
  shift
  for input; do
    right=$((2 * input))
    ands+=("$((2 * var + 2)) $left $((right + 1))" "$((2 * var + 4)) $((left ^ 1)) $right"
      "$((2 * var + 6)) $((2 * var + 3)) $((2 * var + 5))")
    var=$((var + 3)) left=$((2 * var + 1))
  done
  echo "aag $var 10 0 1 $((var - 10))"
  printf '%s\n' 2 4 6 8 10 12 14 16 18 20 "$left" "${ands[@]}"
}
up=$work/up.aag down=$work/down.aag wrong="$work/my files/wrong.aag"
xor_chain 1 2 3 4 5 6 7 8 9 10 >"$up"
xor_chain 10 9 8 7 6 5 4 3 2 1 >"$down"
xor_chain 10 9 8 7 6 5 4 3 2 2 >"$wrong" # input 1 is missing
printf 'aig 3 2' >"$work/broken.aig"

# expect STATUS PATTERN ARGUMENTS...: runs the script; its output needs a line matching PATTERN.
expect() {
  local want=$1 pattern=$2 got=0
  shift 2
  bash "$tool/step_check.sh" "$@" >"$work/out" 2>&1 || got=$?
  if [[ $got -ne $want ]] || ! grep -qE -- "$pattern" "$work/out"; then
    echo "step_check.sh $*: status $got, expected $want and '$pattern'; output:" >&2
    cat "$work/out" >&2
    exit 1
  fi
  if [[ -n $(ls -A "$TMPDIR") ]]; then
    echo "step_check.sh $*: left temporary files" >&2
    exit 1
  fi
}

if [[ $mode == real ]]; then
  expect 0 '^step 2: equivalent \(by ABC, k = ' "$up" "$up" "$down"
  expect 0 '^3 steps: 3 equivalent, 0 not proved, 0 failed$' -j 3 "$up" "$down" "$up" "$down"
  expect 1 '^step 2: not proved ' "$up" "$down" "$wrong"
  expect 1 '^2 steps: 1 equivalent, 1 not proved, 0 failed$' "$up" "$down" "$wrong"
  exit 0
fi

# Prints $FAKE_VERDICT, by default a proof, after checking that both slices are there.
cat >"$work/fake_abc" <<'EOF'
#!/usr/bin/env bash
[[ $1 == -q && $2 =~ ^'&r '(.*)'; &cec -y '(.*)$ && -s ${BASH_REMATCH[1]} && -s ${BASH_REMATCH[2]} ]] || exit 9
printf '%b\n' "${FAKE_VERDICT-Networks are equivalent.  Time = 0.00 sec}"
if [[ -n ${FAKE_HANG-} ]]; then
  trap '' TERM
  sleep 30
fi
exit "${FAKE_STATUS-0}"
EOF
chmod +x "$work/fake_abc"
export AIG_ABC=$work/fake_abc

# Closed by merging; ABC would fail here.
FAKE_STATUS=1 expect 0 '^step 1: equivalent \(by merging' "$fixtures/shared_dup.aag" "$fixtures/shared_dup.aig"
# Only a proof counts, and a difference between slices is never reported as one between files.
expect 0 '^step 1: equivalent \(by ABC, k = 4' "$up" "$down"
for verdict in "Networks are NOT EQUIVALENT." "Networks are UNDECIDED." "" \
  "abc> Networks are equivalent" "Networks are equivalently broken" \
  "Networks are equivalent.\nNetworks are NOT EQUIVALENT."; do
  FAKE_VERDICT=$verdict expect 1 '^step 1: not proved \(tried k = 0 2;' -k "0 2" "$up" "$down"
done
FAKE_STATUS=1 expect 1 '^step 1: not proved' "$up" "$down"
# The limit holds even when ABC ignores SIGTERM and leaves a child behind.
SECONDS=0
FAKE_HANG=1 expect 1 '^step 1: not proved' -t 1 -k 4 "$up" "$down"
[[ $SECONDS -lt 25 ]]
# Errors win over unproved steps, and the other steps still run.
expect 2 '^2 steps: 1 equivalent, 0 not proved, 1 failed$' "$up" "$down" "$fixtures/and2.aig"
expect 2 '^step 1: error \(interfaces differ' "$up" "$fixtures/and2.aig"
expect 2 '^step 1: error \(.*broken\.aig: ' "$work/broken.aig" "$work/broken.aig"
expect 2 '^step 1: error \(.*none\.aig: ' "$up" "$work/none.aig"
expect 2 '^step 1: error \(invalid K' -k 251 "$up" "$down"
expect 2 '^usage' "$up"
expect 2 '^error: invalid -j' -j 0 "$up" "$down"
expect 2 '^error: invalid -k' -k "4 x" "$up" "$down"
expect 2 '^error: invalid -k' -k 04 "$up" "$down" # the slices would be named k4
AIG_ABC=$work/none expect 2 '^error: no ABC' "$up" "$down"
expect 0 '^usage' -h

# pair_slice alone: open outputs leave readable slices with matching interfaces.
status=0
"$tool/pair_slice" "$up" "$wrong" "$work/s" 0 3 >"$work/out" || status=$?
[[ $status -eq 1 ]]
for k in 0 3; do
  read -r _ _ inputs_a _ outputs_a _ < <(head -n 1 "$work/s.k$k.a.aig")
  read -r _ _ inputs_b _ outputs_b _ < <(head -n 1 "$work/s.k$k.b.aig")
  [[ $inputs_a == "$inputs_b" && $outputs_a == 1 && $outputs_b == 1 ]]
  "$tool/pair_slice" "$work/s.k$k.a.aig" "$work/s.k$k.a.aig" "$work/t" 0 >/dev/null
done
