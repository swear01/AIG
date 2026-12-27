#!/usr/bin/env bash
# Runs as root on a Colab runtime: installs the tools of ci/runner/Dockerfile, runs one CI job
# as an unprivileged user, and releases the runtime. Started by dispatcher.py, which passes the
# pinned versions, the single-use runner configuration (JITCONFIG) and LIFETIME.
# ./status is preparing, listening, working, done or failed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
DIR=$PWD USER_NAME=runner IDLE_LIMIT=420
JOB_CONFIG=$JITCONFIG
unset JITCONFIG

status() { echo "$1" > status.new; mv status.new status; echo "$(date -u +%T) $1"; }
release() { curl -s -m 30 -X POST "http://$TBE_RUNTIME_ADDR/unassign" >/dev/null || true; }
status preparing
# Whatever happens below, and whoever still watches, the runtime ends.
(sleep "$LIFETIME"; while true; do release; sleep 30; done) &
finish() {
  local rc=$?
  if [[ $rc == 0 ]]; then status 'done'; else status "failed $rc"; sleep 60; fi
  while true; do release; sleep 30; done
}
trap finish EXIT

# fetch URL SHA256 FILE
fetch() {
  curl -fsSL --retry 3 -o "$3" "$1"
  echo "$2  $3" | sha256sum -c --quiet
}
tmp=$(mktemp -d)

# The parts of the CUDA toolkit that the build uses, from NVIDIA's redistributables. The pinned
# manifest holds the hash of every archive.
cuda() {
  local base=https://developer.download.nvidia.com/compute/cuda/redist part path sha
  fetch "$base/redistrib_$CUDA_VERSION.json" "$CUDA_MANIFEST_SHA256" "$tmp/cuda.json"
  mkdir -p /opt/cuda
  for part in cuda_nvcc cuda_crt cuda_cudart libnvvm cccl cuda_nvml_dev cuda_nvtx \
      cuda_profiler_api libnvptxcompiler cuda_culibos cuda_ctadvisor cuda_tileiras \
      cuda_nvdisasm cuda_cuobjdump; do
    read -r path sha < <(python3 -I -c 'import json, sys
p = json.load(open(sys.argv[1]))[sys.argv[2]]["linux-x86_64"]
print(p["relative_path"], p["sha256"])' "$tmp/cuda.json" "$part")
    fetch "$base/$path" "$sha" "$tmp/$part.tar.xz"
    tar -xJf "$tmp/$part.tar.xz" -C /opt/cuda --strip-components=1
  done
  [[ -e /opt/cuda/lib64 ]] || ln -s lib /opt/cuda/lib64
}
gcc16() {
  fetch "https://github.com/mamba-org/micromamba-releases/releases/download/$MICROMAMBA_VERSION/micromamba-linux-64" \
    "$MICROMAMBA_SHA256" "$tmp/micromamba"
  chmod +x "$tmp/micromamba"
  MAMBA_ROOT_PREFIX=$tmp/mamba "$tmp/micromamba" create -y -q -p /opt/gcc-16.2 \
    --override-channels -c conda-forge gcc=16.2.0 gxx=16.2.0 >/dev/null
  ln -s /opt/gcc-16.2/bin/gcc /usr/local/bin/gcc-16
  ln -s /opt/gcc-16.2/bin/g++ /usr/local/bin/g++-16
}
cmake4() {
  fetch "https://github.com/Kitware/CMake/releases/download/v$CMAKE_VERSION/cmake-$CMAKE_VERSION-linux-x86_64.tar.gz" \
    "$CMAKE_SHA256" "$tmp/cmake.tgz"
  mkdir -p /opt/cmake
  tar -xzf "$tmp/cmake.tgz" -C /opt/cmake --strip-components=1
}
abc() {
  fetch "$ABC_BINARY_URL" "$ABC_BINARY_SHA256" "$tmp/abc.gz"
  gunzip "$tmp/abc.gz"
  install -m 0755 "$tmp/abc" /usr/local/bin/abc
}
runner() {
  fetch "https://github.com/actions/runner/releases/download/v$RUNNER_VERSION/actions-runner-linux-x64-$RUNNER_VERSION.tar.gz" \
    "$RUNNER_SHA256" "$tmp/runner.tgz"
  mkdir -p /opt/actions-runner
  tar -xzf "$tmp/runner.tgz" -C /opt/actions-runner
}
export DEBIAN_FRONTEND=noninteractive
# Colab's own package sources include some that fail; the packages here come from Ubuntu.
{ apt-get update -qq || true; apt-get install -y -qq --no-install-recommends ninja-build zstd jq; } >/dev/null 2>&1
jobs_=()
for part in cuda gcc16 cmake4 abc runner; do
  (set -e; "$part"; echo "$(date -u +%T) $part") & jobs_+=($!)
done
for job in "${jobs_[@]}"; do wait "$job"; done
rm -rf "$tmp"

useradd -m "$USER_NAME"
/opt/actions-runner/bin/installdependencies.sh >/dev/null 2>&1
chown -R "$USER_NAME" /opt/actions-runner
# Rejects fork pull requests, as on our own hosts. Root owns it, so a job cannot replace it.
install -D -m 0755 "$DIR/job-started.sh" /opt/aig-runner/job-started.sh

# A clean environment: nothing of the runtime's own variables reaches the job.
runuser -u "$USER_NAME" -- env -i HOME="/home/$USER_NAME" USER="$USER_NAME" LANG=C.UTF-8 \
  PATH=/opt/cuda/bin:/opt/cmake/bin:/usr/local/bin:/usr/bin:/bin \
  LD_LIBRARY_PATH=/usr/lib64-nvidia \
  ACTIONS_RUNNER_HOOK_JOB_STARTED=/opt/aig-runner/job-started.sh \
  ACTIONS_RUNNER_INPUT_JITCONFIG="$JOB_CONFIG" \
  bash -c 'cd /opt/actions-runner && exec ./run.sh' > runner.log 2>&1 &
runner_pid=$!
started=$SECONDS
while kill -0 "$runner_pid" 2>/dev/null; do
  if grep -q 'Running job: ' runner.log; then
    [[ $(<status) == working ]] || status working
  elif grep -q 'Listening for Jobs' runner.log; then
    [[ $(<status) == listening ]] || status listening
    # A run cancelled at this point never sends its job.
    ((SECONDS - started < IDLE_LIMIT)) || { echo 'no job came'; pkill -u "$USER_NAME" || true; break; }
  fi
  sleep 3
done
wait "$runner_pid" || true
grep -E 'Running job|completed with result' runner.log || true
