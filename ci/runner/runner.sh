#!/usr/bin/env bash
# Host-side control for the AIG self-hosted runners. See README.md.
#   runner.sh build     build the image
#   runner.sh loop      register, run one job, repeat (what the service runs)
#   runner.sh install   install and start the systemd user service
#   runner.sh uninstall stop and remove the service
#   runner.sh status    service, container and GitHub runner state
#   runner.sh probe     GPU memory and runner state as one JSON line (for ci/dispatch)
set -euo pipefail

REPO="${AIG_RUNNER_REPO:-swear01/AIG}"
# gpu: builds and tests. pick: only asks the dispatcher where to run; no GPU, no volume.
KIND="${AIG_RUNNER_KIND:-gpu}"
NAME="${AIG_RUNNER_NAME:-aig-$KIND}"
IMAGE="${AIG_RUNNER_IMAGE:-aig-$KIND-runner:latest}"
VOLUME="${AIG_RUNNER_VOLUME:-aig-runner-work}"
JOB_NAME='CUDA build and tests (self-hosted GPU)'  # as in ci.yml
LOCK="${AIG_GPU_LOCK:-/tmp/aig-ge-gpu.lock}"
# Tells hosts that share a home directory, and so this unit, apart. A digest,
# because runner names appear in the public job log.
HOST_ID="${AIG_RUNNER_HOST_ID:-$(sha256sum /etc/machine-id | cut -c1-8)}"
# Host directory. Mounted read-only in the job, so pull-request code cannot
# change it. Replaced only after GitHub reports a successful push to main.
# One per host: swapping it would break a job that is copying it elsewhere.
SEALED="${AIG_SCCACHE_MAIN:-$HOME/.aig-ci/sccache-main-$HOST_ID}"
# Free GPU memory a CI run needs, in MiB. The tests were measured at 3.2 GiB together on an
# RTX 4090; the rest is margin, as they use more when more is free. A file can override it.
MIN_FREE_FILE="${AIG_GPU_MIN_FREE_FILE:-$HOME/.config/aig-ci/min-free-mib}"
MIN_FREE_MIB=$(cat "$MIN_FREE_FILE" 2>/dev/null) || MIN_FREE_MIB=6144
RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
DISPATCH_DIR="${AIG_DISPATCH_DIR:-$RUNTIME_DIR/aig-dispatch}"
# Failures in a row of the running loop; absent when no loop runs.
FAILURES_FILE="$RUNTIME_DIR/$NAME.failures"
RETRY_MIN=30    # seconds after the first failure
RETRY_MAX=1800  # the wait doubles with every further failure up to this
UNIT=aig-gpu-runner.service
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cmd_build() {
  docker build --pull --target "$KIND" -t "$IMAGE" "$HERE"
}

# A crash between the two renames leaves the snapshot directory missing.
# The stage directory is a finished copy; the .old directory is the previous
# snapshot. Prefer the finished copy.
restore_sealed() {
  local stage=${SEALED}.stage old=${SEALED}.old
  [[ -d $SEALED ]] && return 0
  if [[ -d $stage ]] && [[ -n $(ls -A "$stage" 2>/dev/null || true) ]]; then
    mv "$stage" "$SEALED"
  elif [[ -d $old ]]; then
    mv "$old" "$SEALED"
  fi
}

# Prints the conclusion of the push-to-main CI job that ran on runner $1, or
# nothing when it ran another job. Returns 1 when GitHub cannot be asked.
main_job_conclusion() {
  local runner_name=$1 ids id line
  ids=$(gh api "repos/$REPO/actions/workflows/ci.yml/runs?branch=main&event=push&per_page=5" \
    --jq '.workflow_runs[].id') || return 1
  for id in $ids; do
    [[ $id =~ ^[0-9]+$ ]] || return 1
    line=$(gh api "repos/$REPO/actions/runs/$id/jobs" \
      --jq ".jobs[] | select(.runner_name==\"$runner_name\" and .name==\"$JOB_NAME\") | .conclusion // \"pending\"") || return 1
    [[ -z $line ]] || { printf '%s\n' "$line"; return 0; }
  done
}

# Copy the main job's cache onto the sealed directory. A pull request can
# write the work volume, so the decision uses the GitHub job record, not a
# file the job created. An API error skips the update: the old snapshot stays.
promote_main_cache() {
  local runner_name=$1 conclusion attempt
  for attempt in 1 2 3 4 5 6; do
    conclusion=$(main_job_conclusion "$runner_name") \
      || { echo 'sccache: GitHub API error; snapshot not updated' >&2; return 0; }
    [[ $conclusion == pending ]] || break
    sleep 5  # GitHub records the conclusion shortly after the runner exits
  done
  [[ $conclusion == success ]] || return 0
  local stage=${SEALED}.stage old=${SEALED}.old
  rm -rf "$stage"
  mkdir -p "$stage"
  docker rm -f aig-sccache-promote >/dev/null 2>&1 || true
  # The callers test this function's status, which turns set -e off for the
  # whole call, so the copy's status has to be checked directly.
  if ! docker run --rm --name aig-sccache-promote --entrypoint /bin/bash \
    --mount "type=volume,src=$VOLUME,dst=/work,readonly" \
    --mount "type=bind,src=$stage,dst=/dest" \
    "$IMAGE" -c '[[ -d /work/sccache/refs_heads_main ]] && cp -a /work/sccache/refs_heads_main/. /dest/'; then
    echo "sccache: snapshot copy failed for $runner_name" >&2
    rm -rf "$stage"
    return 0
  fi
  if [[ -z $(ls -A "$stage") ]]; then
    rm -rf "$stage"
    return 0
  fi
  rm -rf "$old"
  mv "$SEALED" "$old"
  if ! mv "$stage" "$SEALED"; then
    mv "$old" "$SEALED" || true
    echo "sccache: snapshot swap failed; restored the previous one" >&2
    return 0
  fi
  rm -rf "$old"
  echo "sccache: sealed main cache updated from $runner_name"
}

# Registers one runner and waits for it. Returns 0 only when it ran a job.
run_once() {
  # Before any API call: a host without the image must not touch GitHub.
  docker image inspect "$IMAGE" >/dev/null 2>&1 \
    || { echo "no image $IMAGE (or Docker is not answering); run: ci/runner/runner.sh build" >&2; return 1; }
  # The container runs as root, which only rootless Docker maps to this account.
  [[ $(docker info --format '{{.SecurityOptions}}') == *name=rootless* ]] \
    || { echo 'this Docker daemon is not rootless' >&2; return 1; }
  local -a options=(--cap-drop ALL --security-opt no-new-privileges)
  local labels
  if [[ $KIND == pick ]]; then
    labels=self-hosted,${AIG_PICK_LABEL:-aig-pick}
    [[ -d $DISPATCH_DIR ]] || { echo "no dispatcher: $DISPATCH_DIR is missing" >&2; return 1; }
    options+=(--cpus 1 --memory 1g --memory-swap 1g --pids-limit 256
      --mount "type=bind,src=$DISPATCH_DIR,dst=/run/aig-dispatch,readonly")
  else
    labels=self-hosted,linux,x64,gpu,$NAME-$HOST_ID
    # The lock must exist as a file; a missing bind source would fail the run.
    [[ -f "$LOCK" ]] || { touch "$LOCK"; chmod 0666 "$LOCK"; }
    restore_sealed
    mkdir -p "$SEALED"
    options+=(--gpus all -e AIG_GPU_MIN_FREE_MIB="$MIN_FREE_MIB"
      --mount "type=volume,src=$VOLUME,dst=/work"
      --mount "type=bind,src=$LOCK,dst=/tmp/aig-ge-gpu.lock"
      --mount "type=bind,src=$SEALED,dst=/sccache-main,readonly")
  fi
  local token ids id prefix="$NAME-$HOST_ID-" runner_name log rc=0
  runner_name="$prefix$(date +%Y%m%d-%H%M%S)"
  # A runner killed mid-job (stop, reboot) leaves an offline entry whose
  # session lingers on GitHub; remove those and register under a new name.
  # Only this host's: another host's runner is offline between registering and
  # connecting, and deleting it then makes that host start over.
  ids=$(gh api "repos/$REPO/actions/runners" --paginate \
    --jq ".runners[] | select(.status == \"offline\" and (.name | startswith(\"$prefix\"))) | .id") \
    || { echo 'cannot list the runners' >&2; return 1; }
  for id in $ids; do
    [[ $id =~ ^[0-9]+$ ]] || { echo "unexpected runner id: $id" >&2; return 1; }
    gh api -X DELETE "repos/$REPO/actions/runners/$id" >/dev/null || return 1
  done
  token=$(gh api -X POST "repos/$REPO/actions/runners/registration-token" --jq .token) \
    || { echo 'no registration token (gh needs repo admin rights)' >&2; return 1; }
  [[ -n "$token" && "$token" != null ]] || { echo 'empty registration token' >&2; return 1; }
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  log=$(mktemp)
  printf '%s\n' "$token" | docker run --rm -i --init --name "$NAME" \
    "${options[@]}" \
    -e RUNNER_URL="https://github.com/$REPO" \
    -e RUNNER_NAME="$runner_name" \
    -e RUNNER_LABELS="$labels" \
    "$IMAGE" | tee "$log" || rc=$?
  if ! grep -q 'Running job: ' "$log"; then
    rm -f "$log"
    echo "runner exited with status $rc without a job" >&2
    return 1
  fi
  rm -f "$log"
  [[ $KIND != gpu ]] || promote_main_cache "$runner_name"
}

# The wait after a failure that followed a wait of $1 seconds.
next_wait() { echo $(($1 * 2 < RETRY_MAX ? $1 * 2 : RETRY_MAX)); }

cmd_loop() {
  local pause=$RETRY_MIN failures=0 started
  trap 'docker stop -t 30 "$NAME" >/dev/null 2>&1; exit 0' TERM INT
  trap 'rm -f "$FAILURES_FILE"' EXIT
  while true; do
    started=$SECONDS
    run_once &
    if wait $!; then
      failures=0 pause=$RETRY_MIN
      [[ $KIND != pick ]] || pause=1  # a run needs a pick runner up to twice
    else
      # A runner that stayed up for a while was working; its end is a new failure.
      ((SECONDS - started < 600)) || failures=0 pause=$RETRY_MIN
      if ((failures++ == 0)); then pause=$RETRY_MIN; else pause=$(next_wait "$pause"); fi
      echo "attempt failed ($failures in a row); next one in $pause s" >&2
    fi
    echo "$failures" > "$FAILURES_FILE"
    sleep "$pause" &
    wait $!
  done
}

# {"label","ready","busy","locked","free_mib","min_free_mib"}. ready: a runner is up, or the
# loop is between two of them. locked: someone other than a CI job holds the GPU lock.
cmd_probe() {
  local free ready=false busy=false locked=false top
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if top=$(docker top "$NAME" -eo pid,comm 2>/dev/null); then
    if grep -q Runner.Worker <<<"$top"; then
      ready=true busy=true
    elif [[ $(docker logs "$NAME" 2>&1) == *'Listening for Jobs'* ]]; then
      ready=true
    fi
  fi
  [[ $(cat "$FAILURES_FILE" 2>/dev/null) != 0 ]] || ready=true
  if [[ $busy == false && -e $LOCK ]] && ! flock -n "$LOCK" true; then locked=true; fi
  printf '{"label":"%s","ready":%s,"busy":%s,"locked":%s,"free_mib":%d,"min_free_mib":%d}\n' \
    "$NAME-$HOST_ID" "$ready" "$busy" "$locked" "$free" "$MIN_FREE_MIB"
}

cmd_install() {
  local dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user" gh_bin docker_bin
  # systemd user services get a minimal PATH; keep the directories of gh and docker.
  gh_bin="$(command -v gh)" || { echo 'gh not found' >&2; exit 1; }
  docker_bin="$(command -v docker)" || { echo 'docker not found' >&2; exit 1; }
  mkdir -p "$dir"
  cat > "$dir/$UNIT" <<UNIT_EOF
[Unit]
Description=AIG self-hosted GPU runner (ephemeral, one job per container)
After=network-online.target

[Service]
ExecStart="$HERE/runner.sh" loop
Restart=always
RestartSec=30
Environment=PATH=${gh_bin%/*}:${docker_bin%/*}:/usr/local/bin:/usr/bin:/bin
Environment=AIG_RUNNER_REPO=$REPO AIG_RUNNER_NAME=$NAME AIG_RUNNER_IMAGE=$IMAGE AIG_RUNNER_VOLUME=$VOLUME AIG_GPU_LOCK=$LOCK

[Install]
WantedBy=default.target
UNIT_EOF
  systemctl --user daemon-reload
  systemctl --user enable --now "$UNIT"
  if [[ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" != yes ]]; then
    echo "note: run 'loginctl enable-linger $USER' so the service starts at boot without a login" >&2
  fi
}

cmd_uninstall() {
  systemctl --user disable --now "$UNIT" || true
  rm -f "${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$UNIT"
  systemctl --user daemon-reload
}

cmd_status() {
  systemctl --user --no-pager status "$UNIT" | head -5 || true
  docker ps --filter "name=^${NAME}\$" --format 'container: {{.Names}} {{.Status}}'
  gh api "repos/$REPO/actions/runners" \
    --jq ".runners[] | select(.name | startswith(\"$NAME-$HOST_ID-\")) | \"github: \(.name) \(.status) busy=\(.busy) labels=\([.labels[].name] | join(\",\"))\""
}

# Sourced by tests/ci/runner_test.sh: define the functions only.
[[ "${BASH_SOURCE[0]}" == "$0" ]] || return 0

case "${1:-}" in
  build) cmd_build ;;
  loop) cmd_loop ;;
  install) cmd_install ;;
  uninstall) cmd_uninstall ;;
  status) cmd_status ;;
  probe) cmd_probe ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
