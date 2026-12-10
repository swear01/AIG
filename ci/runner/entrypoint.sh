#!/usr/bin/env bash
# Registers an ephemeral runner, runs one job, and exits.
# The registration token arrives on stdin, so the host never puts it in the
# container's environment, its command line or `docker inspect`. Inside the
# container it is briefly an argument of config.sh.
set -euo pipefail

: "${RUNNER_URL:?RUNNER_URL is required, e.g. https://github.com/OWNER/REPO}"
: "${RUNNER_NAME:?RUNNER_NAME is required}"
RUNNER_LABELS="${RUNNER_LABELS:-self-hosted,linux,x64,gpu}"

IFS= read -r token || true
[[ -n "$token" ]] || { echo 'no registration token on stdin' >&2; exit 1; }

cd /opt/actions-runner
./config.sh --unattended --ephemeral --replace \
  --url "$RUNNER_URL" --token "$token" \
  --name "$RUNNER_NAME" --labels "$RUNNER_LABELS" \
  --work /work
unset token

exec ./run.sh
