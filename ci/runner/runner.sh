#!/usr/bin/env bash
# Host-side control for the AIG self-hosted GPU runner. See README.md.
#   runner.sh build     build the image
#   runner.sh loop      register, run one job, repeat (what the service runs)
#   runner.sh install   install and start the systemd user service
#   runner.sh uninstall stop and remove the service
#   runner.sh status    service, container and GitHub runner state
set -euo pipefail

REPO="${AIG_RUNNER_REPO:-swear01/AIG}"
NAME="${AIG_RUNNER_NAME:-aig-gpu}"
IMAGE="${AIG_RUNNER_IMAGE:-aig-gpu-runner:latest}"
VOLUME="${AIG_RUNNER_VOLUME:-aig-runner-work}"
LOCK="${AIG_GPU_LOCK:-/tmp/aig-ge-gpu.lock}"
# Host directory. Mounted read-only in the job, so pull-request code cannot
# change it. Replaced only after GitHub reports a successful push to main.
SEALED="${AIG_SCCACHE_MAIN:-$HOME/.aig-ci/sccache-main}"
UNIT=aig-gpu-runner.service
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cmd_build() {
  docker build --pull --build-arg RUNNER_UID="$(id -u)" -t "$IMAGE" "$HERE"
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

# Copy the main job's cache onto the sealed directory. A pull request can
# write the work volume, so the decision uses the GitHub job record, not a
# file the job created. Returns 1 when that record is not visible yet.
promote_main_cache() {
  local runner_name=$1 id line conclusion job_name event branch
  local -a ids
  mapfile -t ids < <(gh api "repos/$REPO/actions/runs?per_page=10" --jq '.workflow_runs[].id')
  for id in "${ids[@]}"; do
    [[ -n $id ]] || continue
    line=$(gh api "repos/$REPO/actions/runs/$id/jobs" \
      --jq ".jobs[] | select(.runner_name==\"${runner_name}\") | [.conclusion,.name] | @tsv") || return 1
    [[ -n $line ]] || continue
    conclusion=${line%%$'\t'*}
    job_name=${line#*$'\t'}
    [[ -n $conclusion && $conclusion != null ]] || return 1
    if [[ $conclusion != success || $job_name != "CUDA build and tests (self-hosted GPU)" ]]; then
      return 0
    fi
    event=$(gh api "repos/$REPO/actions/runs/$id" --jq .event)
    branch=$(gh api "repos/$REPO/actions/runs/$id" --jq .head_branch)
    [[ $event == push && $branch == main ]] || return 0
    local stage=${SEALED}.stage old=${SEALED}.old
    rm -rf "$stage"
    mkdir -p "$stage"
    docker rm -f aig-sccache-promote >/dev/null 2>&1 || true
    # This function is called from `&&`, which turns set -e off for the whole
    # call, so the copy's status has to be checked directly.
    if ! docker run --rm --name aig-sccache-promote --entrypoint /bin/bash \
      --mount "type=volume,src=$VOLUME,dst=/work,readonly" \
      --mount "type=bind,src=$stage,dst=/dest" \
      "$IMAGE" -c '[[ -d /work/sccache/refs_heads_main ]] && cp -a /work/sccache/refs_heads_main/. /dest/'; then
      echo "sccache: snapshot copy failed for $runner_name" >&2
      rm -rf "$stage"
      return 0
    fi
    if [[ -n $(ls -A "$stage") ]]; then
      rm -rf "$old"
      mv "$SEALED" "$old"
      if ! mv "$stage" "$SEALED"; then
        mv "$old" "$SEALED" || true
        echo "sccache: snapshot swap failed; restored the previous one" >&2
        return 0
      fi
      rm -rf "$old"
      echo "sccache: sealed main cache updated from $runner_name"
    else
      rm -rf "$stage"
    fi
    return 0
  done
  return 1
}

run_once() {
  # The lock must exist as a file; a missing bind source would fail the run.
  [[ -f "$LOCK" ]] || { touch "$LOCK"; chmod 0666 "$LOCK"; }
  restore_sealed
  mkdir -p "$SEALED"
  local token id runner_name rc
  runner_name="$NAME-$(date +%Y%m%d-%H%M%S)"
  # A runner killed mid-job (stop, reboot) leaves an offline entry whose
  # session lingers on GitHub; remove those and register under a new name.
  # Hosts serving the same repo need distinct AIG_RUNNER_NAME values.
  for id in $(gh api "repos/$REPO/actions/runners" --paginate \
      --jq ".runners[] | select(.status == \"offline\" and (.name | startswith(\"$NAME-\"))) | .id"); do
    gh api -X DELETE "repos/$REPO/actions/runners/$id" || true
  done
  token="$(gh api -X POST "repos/$REPO/actions/runners/registration-token" --jq .token)" || token=
  [[ -n "$token" && "$token" != null ]] || { echo 'no registration token (gh needs repo admin rights)' >&2; return 1; }
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  set +e
  printf '%s\n' "$token" | docker run --rm -i --init --name "$NAME" \
    --gpus all \
    --cap-drop ALL --security-opt no-new-privileges \
    --mount "type=volume,src=$VOLUME,dst=/work" \
    --mount "type=bind,src=$LOCK,dst=/tmp/aig-ge-gpu.lock" \
    --mount "type=bind,src=$SEALED,dst=/sccache-main,readonly" \
    -e RUNNER_URL="https://github.com/$REPO" \
    -e RUNNER_NAME="$runner_name" \
    -e RUNNER_LABELS="self-hosted,linux,x64,gpu" \
    "$IMAGE"
  rc=$?
  set -e
  local attempt
  for attempt in 1 2 3 4 5 6 7 8; do
    promote_main_cache "$runner_name" && break
    sleep 4
  done
  return "$rc"
}

cmd_loop() {
  trap 'docker stop -t 30 "$NAME" >/dev/null 2>&1; exit 0' TERM INT
  while true; do
    run_once &
    wait $! || echo "runner exited with status $?; restarting in 30 s" >&2
    sleep 30 &
    wait $!
  done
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
    --jq ".runners[] | select(.name | startswith(\"$NAME-\")) | \"github: \(.name) \(.status) busy=\(.busy) labels=\([.labels[].name] | join(\",\"))\""
}

case "${1:-}" in
  build) cmd_build ;;
  loop) cmd_loop ;;
  install) cmd_install ;;
  uninstall) cmd_uninstall ;;
  status) cmd_status ;;
  *) sed -n '2,8p' "$0"; exit 2 ;;
esac
