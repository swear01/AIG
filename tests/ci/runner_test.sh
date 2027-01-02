#!/usr/bin/env bash
# ci/runner/runner.sh with stub gh and docker commands: what it asks GitHub, which runners it
# deletes, and when it copies the compiler cache.
set -uo pipefail
script=$1
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
mkdir "$dir/bin"
cat > "$dir/bin/gh" <<'EOF'
#!/usr/bin/env bash
echo "gh $*" >> "$STUB/calls"
case "$*" in
  *DELETE*) [[ ! -e $STUB/delete_fails ]] ;;
  *registration-token*) cat "$STUB/token" ;;
  *workflows/ci.yml/runs*) cat "$STUB/runs"; [[ ! -e $STUB/runs_fail ]] ;;
  *actions/runs/*/jobs*) cat "$STUB/conclusion" ;;
  *actions/runners*) cat "$STUB/runners"; [[ ! -e $STUB/list_fails ]] ;;
  *) exit 1 ;;
esac
EOF
cat > "$dir/bin/docker" <<'EOF'
#!/usr/bin/env bash
echo "docker $*" >> "$STUB/calls"
case "$*" in
  "image inspect"*) [[ ! -e $STUB/no_image ]] ;;
  info*) [[ -e $STUB/rootful ]] && echo '[name=seccomp,profile=builtin]' || echo '[name=seccomp,profile=builtin name=rootless]' ;;
  *aig-sccache-promote*--mount*) # the copy: write into the directory bound at /dest
    all="$*"; dest=${all#*type=bind,src=}; echo new > "${dest%%,dst=/dest*}/cache" ;;
  "run --rm -i"*) cat > /dev/null; cat "$STUB/output" ;;
esac
EOF
chmod +x "$dir/bin/"*
export PATH="$dir/bin:$PATH" STUB="$dir/stub"
export XDG_RUNTIME_DIR=$dir AIG_GPU_MIN_FREE_FILE=$dir/min-free
export AIG_RUNNER_HOST_ID=host1 AIG_GPU_LOCK="$dir/lock" AIG_SCCACHE_MAIN="$dir/sealed"

fail=0
run() {  # expected status of run_once; the stub state is set up before
  bash -c 'source "$1"; sleep() { :; }; run_once' _ "$script" > "$dir/out" 2>&1
  local got=$?
  [[ $got == "$1" ]] || { echo "FAIL: $name: status $got"; sed 's/^/  /' "$dir/out"; fail=1; }
}
calls() {  # expected count, pattern
  local got; got=$(grep -c -- "$2" "$STUB/calls")
  [[ $got == "$1" ]] || { echo "FAIL: $name: $got calls match '$2', expected $1"; fail=1; }
}
reset() {
  name=$1
  rm -rf "$STUB" "$dir/sealed"*; mkdir -p "$STUB" "$dir/sealed"
  : > "$STUB/calls"; : > "$STUB/runners"; echo old > "$dir/sealed/cache"
  echo token > "$STUB/token"; echo 7 > "$STUB/runs"; echo success > "$STUB/conclusion"
  echo 'Running job: x' > "$STUB/output"
}
cache() { [[ $(cat "$dir/sealed/cache") == "$1" ]] || { echo "FAIL: $name: cache is not $1"; fail=1; }; }

reset 'successful main job'; run 0; cache new
calls 1 'startswith("aig-gpu-host1-")'
calls 1 'RUNNER_NAME=aig-gpu-host1-'

reset 'no image'; touch "$STUB/no_image"; run 1; calls 0 '^gh'

reset 'rootful Docker'; touch "$STUB/rootful"; run 1; calls 0 '^gh'; calls 0 'docker run'

reset 'offline runners of this host'; printf '11\n12\n' > "$STUB/runners"; run 0; calls 2 'DELETE.*runners/1[12]$'

# gh prints the error body on stdout when a request fails.
reset 'rate limit'; echo '{ "status": 403, 2 }' > "$STUB/runners"; touch "$STUB/list_fails"
run 1; calls 0 DELETE; calls 0 registration-token; calls 0 'docker run'

reset 'unexpected list'; echo '"x"' > "$STUB/runners"; run 1; calls 0 DELETE

reset 'no job'; echo 'registration has been deleted' > "$STUB/output"; run 1; calls 1 '/runners/registration-token'
calls 0 'actions/runs'; calls 0 'workflows/ci.yml'; cache old

reset 'pull request job'; : > "$STUB/conclusion"; run 0; calls 1 'actions/runs/7/jobs'; cache old

reset 'failed main job'; echo failure > "$STUB/conclusion"; run 0; cache old

reset 'API error after the job'; echo '{}' > "$STUB/runs"; touch "$STUB/runs_fail"; run 0; calls 1 'workflows/ci.yml'; cache old

reset 'conclusion never recorded'; echo pending > "$STUB/conclusion"; run 0; calls 6 'actions/runs/7/jobs'; cache old

reset 'labels'; echo 5000 > "$dir/min-free"; run 0
calls 1 'RUNNER_LABELS=self-hosted,linux,x64,gpu,aig-gpu-host1 '; calls 1 'AIG_GPU_MIN_FREE_MIB=5000'
rm "$dir/min-free"

# The pick container gets no GPU, no volume and no cache, and promotes nothing.
export AIG_RUNNER_KIND=pick
reset 'pick without a dispatcher'; run 1; calls 0 '^gh'
mkdir "$dir/aig-dispatch"
reset 'pick'; run 0; calls 1 'RUNNER_LABELS=self-hosted,aig-pick '
calls 1 '--memory 1g'; calls 0 '--gpus'; calls 0 'type=volume'; calls 0 '/sccache-main'; calls 0 'actions/runs'
AIG_PICK_LABEL=aig-colab-vm run 0; calls 1 'RUNNER_LABELS=self-hosted,aig-colab-vm '
unset AIG_RUNNER_KIND

# probe: what the dispatcher reads.
cat > "$dir/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
echo 7000
EOF
chmod +x "$dir/bin/nvidia-smi"
probe() {  # expected fields, docker top output, docker logs output
  sed -i '/# probe$/d' "$dir/bin/docker"
  printf '[[ $1 != top ]] || { echo "%s"; [[ -n "%s" && "$*" == *pid* ]]; exit; } # probe\n' "$2" "$2" >> "$dir/bin/docker"
  # More output than a pipe holds follows, as a reader that stops early would break it.
  printf '[[ $1 != logs ]] || { echo "%s"; seq 100000; } # probe\n' "$3" >> "$dir/bin/docker"
  local got; got=$(bash "$script" probe)
  [[ $got == "{\"label\":\"aig-gpu-host1\",$1,\"free_mib\":7000,\"min_free_mib\":6144}" ]] \
    || { echo "FAIL: $name: $got"; fail=1; }
}
name='probe: no container'; probe '"ready":false,"busy":false,"locked":false' '' ''
name='probe: registering'; probe '"ready":false,"busy":false,"locked":false' Runner.Listener 'Settings Saved'
name='probe: idle'; probe '"ready":true,"busy":false,"locked":false' Runner.Listener 'Listening for Jobs'
name='probe: busy'; probe '"ready":true,"busy":true,"locked":false' Runner.Worker ''
echo 0 > "$dir/aig-gpu.failures"
name='probe: between runners'; probe '"ready":true,"busy":false,"locked":false' '' ''
echo 2 > "$dir/aig-gpu.failures"
name='probe: failing'; probe '"ready":false,"busy":false,"locked":false' '' ''
exec 9>>"$dir/lock"; flock 9
name='probe: benchmark'; probe '"ready":true,"busy":false,"locked":true' Runner.Listener 'Listening for Jobs'
name='probe: CI tests hold the lock'; probe '"ready":true,"busy":true,"locked":false' Runner.Worker ''
exec 9>&-

# The wait grows with every failure in a row and starts over after a job.
name=backoff
got=$(bash -c 'source "$1"
  n=0; run_once() { return "$(sed -n "$((n + 1))p" "$STUB/results")"; }
  sleep() { echo "$1"; }
  wait() { builtin wait "$@"; local rc=$?; n=$((n + 1)); ((n < 24)) || exit 0; return $rc; }
  printf "%s\n" 1 - 1 - 1 - 0 - 1 - 1 - 1 - 1 - 1 - 1 - 1 - > "$STUB/results"
  cmd_loop 2>/dev/null' _ "$script" | tr '\n' ' ')
[[ $got == "30 60 120 30 30 60 120 240 480 960 1800 "* ]] || { echo "FAIL: $name: $got"; fail=1; }
exit $fail
