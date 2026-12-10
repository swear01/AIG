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
UNIT=aig-gpu-runner.service
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cmd_build() {
  docker build --pull --build-arg RUNNER_UID="$(id -u)" -t "$IMAGE" "$HERE"
}

run_once() {
  # The lock must exist as a file; a missing bind source would fail the run.
  [[ -f "$LOCK" ]] || { touch "$LOCK"; chmod 0666 "$LOCK"; }
  local token id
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
  printf '%s\n' "$token" | docker run --rm -i --init --name "$NAME" \
    --gpus all \
    --cap-drop ALL --security-opt no-new-privileges \
    --mount "type=volume,src=$VOLUME,dst=/work" \
    --mount "type=bind,src=$LOCK,dst=/tmp/aig-ge-gpu.lock" \
    -e RUNNER_URL="https://github.com/$REPO" \
    -e RUNNER_NAME="$NAME-$(date +%Y%m%d-%H%M%S)" \
    -e RUNNER_LABELS="self-hosted,linux,x64,gpu" \
    "$IMAGE"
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
