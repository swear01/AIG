#!/usr/bin/env bash
# The runner's job-started hook (ci/runner/job-started.sh) admits pushes and same-repository
# pull requests, and rejects everything from forks or that it cannot verify.
set -uo pipefail
hook=$1
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
fail=0
check() {  # expected-status payload description
  printf '%s' "$2" > "$dir/event.json"
  GITHUB_EVENT_PATH="$dir/event.json" GITHUB_REPOSITORY=owner/repo bash "$hook" >/dev/null 2>"$dir/err"
  local got=$?
  # A rejection is a deliberate ::error:: line, never a crash.
  if grep -q Traceback "$dir/err" || { [[ $got != 0 ]] && ! grep -q "^::error::" "$dir/err"; }; then
    echo "FAIL: $3 crashed or gave no reason: $(head -1 "$dir/err")"
    fail=1
  fi
  if [[ $1 == 0 && $got != 0 || $1 != 0 && $got == 0 ]]; then
    echo "FAIL: $3 (status $got)"
    fail=1
  fi
}
repo='"repository":{"full_name":"owner/repo"}'
check 0 "{$repo,\"ref\":\"refs/heads/main\"}" push
check 0 "{$repo,\"pull_request\":{\"head\":{\"repo\":{\"full_name\":\"owner/repo\"}}}}" same-repo-pr
check 1 "{$repo,\"pull_request\":{\"head\":{\"repo\":{\"full_name\":\"fork/repo\"}}}}" fork-pr
check 1 "{$repo,\"pull_request\":{\"head\":{\"repo\":null}}}" deleted-fork-pr
check 0 "{$repo,\"workflow_run\":{\"head_repository\":{\"full_name\":\"owner/repo\"}}}" same-repo-workflow-run
check 1 "{$repo,\"workflow_run\":{\"head_repository\":{\"full_name\":\"fork/repo\"}}}" fork-workflow-run
check 1 "{$repo,\"workflow_run\":{\"head_repository\":null}}" deleted-fork-workflow-run
check 0 "{$repo,\"issue\":{\"number\":1}}" issue-comment
check 1 "{$repo,\"issue\":{\"pull_request\":{\"url\":\"x\"}}}" pr-comment
check 1 '[]' non-object
check 1 '{' malformed
if GITHUB_EVENT_PATH= bash "$hook" >/dev/null 2>"$dir/err" || ! grep -q '^::error::' "$dir/err"; then
  echo "FAIL: no payload"
  fail=1
fi
exit $fail
