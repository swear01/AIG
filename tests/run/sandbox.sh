#!/usr/bin/env bash
# Only for repository fixtures. On kernels without the syscall, first require
# the default invocation to fail closed, then opt in to the trusted test mode.
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if LC_ALL=C "$1" run balance --cpu "$2" --out "$work" > /dev/null 2>"$work/log"; then
  exit 0
else
  code=$?
fi
if [[ $code == 1 ]] && grep -Fq 'Landlock required (ABI 3): Function not implemented' "$work/log"; then
  echo 'Landlock unavailable: default rejected; using --no-sandbox for test fixtures' >&2
  echo --no-sandbox
else
  cat "$work/log" >&2
  exit 1
fi
