#!/usr/bin/env bash
# The host that chooses where CI runs. See README.md.
#   dispatch.sh install     install and start the dispatcher, its sweep and the pick runners
#   dispatch.sh uninstall   stop and remove them
#   dispatch.sh status      units, pick runners and Colab runtimes we know of
#   dispatch.sh abc DIR     build the ABC binary for ./pins in DIR (needs Docker; not on this host)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="$(cd "$HERE/../runner" && pwd)/runner.sh"
UNITS="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
PICKERS=(aig-pick-runner@1.service aig-pick-runner@2.service aig-pick-runner@3.service)

cmd_install() {
  local gh docker path host
  gh="$(command -v gh)"; docker="$(command -v docker)"
  path="${gh%/*}:${docker%/*}:/usr/local/bin:/usr/bin:/bin"
  # The unit directory may be on a home that other machines share; only this one runs these.
  host="ConditionHost=$(hostname)"
  mkdir -p "$UNITS"
  cat > "$UNITS/aig-dispatch.service" <<EOF
[Unit]
Description=AIG CI dispatcher
After=network-online.target
$host

[Service]
ExecStart=/usr/bin/python3 "$HERE/dispatcher.py" serve
Environment=PATH=$path
Restart=always
RestartSec=5
CPUQuota=50%
MemoryMax=300M
TasksMax=64
NoNewPrivileges=yes

[Install]
WantedBy=default.target
EOF
  cat > "$UNITS/aig-dispatch-sweep.service" <<EOF
[Unit]
Description=Delete leftover AIG CI Colab runtimes
$host

[Service]
Type=oneshot
ExecStart=/usr/bin/python3 "$HERE/dispatcher.py" sweep
Environment=PATH=$path
TimeoutStartSec=2400
CPUQuota=50%
MemoryMax=300M
EOF
  cat > "$UNITS/aig-dispatch-sweep.timer" <<EOF
[Unit]
Description=Delete leftover AIG CI Colab runtimes
$host

[Timer]
OnBootSec=2min
OnUnitInactiveSec=10min

[Install]
WantedBy=timers.target
EOF
  cat > "$UNITS/aig-pick-runner@.service" <<EOF
[Unit]
Description=AIG CI pick runner %i (ephemeral, one job per container)
After=aig-dispatch.service
$host

[Service]
ExecStart="$RUNNER" loop
Environment=PATH=$path AIG_RUNNER_KIND=pick AIG_RUNNER_NAME=aig-pick-%i AIG_RUNNER_IMAGE=aig-pick-runner:latest
Restart=always
RestartSec=30

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
  systemctl --user enable --now aig-dispatch.service aig-dispatch-sweep.timer "${PICKERS[@]}"
}

cmd_uninstall() {
  systemctl --user disable --now "${PICKERS[@]}" aig-dispatch-sweep.timer aig-dispatch.service || true
  rm -f "$UNITS"/aig-dispatch{,-sweep}.service "$UNITS/aig-dispatch-sweep.timer" "$UNITS/aig-pick-runner@.service"
  systemctl --user daemon-reload
}

cmd_status() {
  systemctl --user --no-pager list-units --all 'aig-dispatch*' 'aig-pick-runner@*' || true
  docker ps --filter name=^aig-pick- --format '{{.Names}} {{.Status}}'
  journalctl --user -u aig-dispatch.service -n 10 --no-pager
}

# Built on Ubuntu 24.04, the system of a Colab runtime, with GCC's libraries linked in.
cmd_abc() {
  local out commit
  out="$(cd "$1" && pwd)"
  commit=$(sed -n 's/^ARG ABC_COMMIT=//p' "$HERE/../runner/Dockerfile")
  docker run --rm -e COMMIT="$commit" -v "$out:/out" ubuntu:24.04 bash -euc '
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends git ca-certificates build-essential
    git clone -q --filter=blob:none https://github.com/berkeley-abc/abc.git /abc
    git -C /abc checkout -q "$COMMIT"
    make -C /abc -j8 ABC_USE_NO_READLINE=1 ABC_USE_PIC=1 LDFLAGS="-static-libstdc++ -static-libgcc" abc
    strip /abc/abc
    gzip -9nc /abc/abc > "/out/abc-${COMMIT:0:12}-linux-x86_64.gz"
    cp /abc/copyright.txt /out/abc-copyright.txt' >&2
  sha256sum "$out/abc-${commit:0:12}-linux-x86_64.gz"
}

case "${1:-}" in
  install) cmd_install ;;
  uninstall) cmd_uninstall ;;
  status) cmd_status ;;
  abc) cmd_abc "${2:?DIR}" ;;
  *) sed -n '2,6p' "$0"; exit 2 ;;
esac
