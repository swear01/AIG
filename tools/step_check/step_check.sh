#!/usr/bin/env bash
# Proves a chain of AIGER files equivalent, one step at a time. Usage: README.md or -h.
set -uo pipefail

usage() {
  cat <<'EOF'
usage: step_check.sh [-j JOBS] [-k "K..."] [-t SECONDS] 0.aig 1.aig [2.aig ...]
Checks every file against the one before it, in the order given.
  -j JOBS     steps to check at the same time (default 1)
  -k "K..."   shared levels to keep below a difference, tried in order (default "4 6 8 10")
  -t SECONDS  limit of each ABC run (default 1200)
Needs ABC: $AIG_ABC, or abc on PATH. Temporary files go to $TMPDIR.
Exit status: 0 every step is equivalent, 1 some step is not proved (it may still be
equivalent), 2 bad usage or input, or a check failed to run.
EOF
}
die() {
  echo "error: $*" >&2
  exit 2
}

jobs=1 levels="4 6 8 10" limit=1200
while getopts j:k:t:h option; do
  case $option in
    j) jobs=$OPTARG ;;
    k) levels=$OPTARG ;;
    t) limit=$OPTARG ;;
    h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
[[ $# -ge 2 ]] || { usage >&2; exit 2; }
[[ $jobs =~ ^[1-9][0-9]*$ ]] || die "invalid -j '$jobs'"
[[ $limit =~ ^[1-9][0-9]*$ ]] || die "invalid -t '$limit'"
[[ $levels =~ ^\ *(0|[1-9][0-9]*)(\ +(0|[1-9][0-9]*))*\ *$ ]] || die "invalid -k '$levels'"

pair_slice=$(dirname "$(realpath "$0")")/pair_slice
[[ -x $pair_slice ]] || die "no pair_slice next to this script; run the copy in the build directory"
abc=$(command -v -- "${AIG_ABC:-abc}") || die "no ABC: set AIG_ABC or put abc on PATH"
abc=$(realpath "$abc")
work=$(mktemp -d) || exit 2
trap 'rm -rf "$work"' EXIT
export pair_slice abc work levels limit

# ABC exits 0 even when it cannot read a file or finds a difference, so only its verdict line
# counts. --foreground lets Ctrl-C reach ABC. The output goes to a file because a pipe would
# also wait for any process ABC leaves behind.
proved_by_abc() {
  local k=$1
  timeout --foreground --kill-after=5 "$limit" \
    "$abc" -q "&r s.k$k.a.aig; &cec -y s.k$k.b.aig" >abc.log 2>/dev/null &&
    grep -qE '^Networks are equivalent([ .]|$)' abc.log &&
    ! grep -q '^Networks are NOT EQUIVALENT' abc.log
}

# Checks one step, prints its line and leaves its result in $work/STEP.result.
check_step() {
  local step=$1 a=$2 b=$3 dir=$work/$1 result=error detail status k
  SECONDS=0
  mkdir "$dir"
  # shellcheck disable=SC2086
  "$pair_slice" "$a" "$b" "$dir/s" $levels >/dev/null 2>"$dir/error"
  status=$?
  if [[ $status -eq 0 ]]; then
    result=equivalent detail="by merging"
  elif [[ $status -eq 1 ]]; then
    result="not proved" detail="tried k = $levels"
    cd "$dir" || exit
    for k in $levels; do
      if proved_by_abc "$k"; then
        result=equivalent detail="by ABC, k = $k"
        break
      fi
    done
    cd - >/dev/null || exit
  else
    detail=$(tail -n 1 "$dir/error")
    detail=${detail#error: }
    detail=${detail:-pair_slice ended with status $status}
  fi
  rm -rf "$dir"
  echo "$result" >"$work/$step.result"
  echo "step $step: $result ($detail; $SECONDS s): $a -> $b"
}
export -f proved_by_abc check_step

steps=$(($# - 1))
for ((step = 1; step <= steps; ++step)); do
  printf '%s\0' "$step" "$1" "$2"
  shift
done | xargs -0 -n 3 -P "$jobs" bash -c 'check_step "$@"' step_check

count() { cat "$work"/*.result 2>/dev/null | grep -cx "$1"; }
equivalent=$(count equivalent) unproved=$(count "not proved")
failed=$((steps - equivalent - unproved)) # includes steps that left no result
echo "$steps steps: $equivalent equivalent, $unproved not proved, $failed failed"
[[ $failed -eq 0 ]] || exit 2
[[ $unproved -eq 0 ]] || exit 1
