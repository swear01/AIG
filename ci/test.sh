#!/usr/bin/env bash
# Runs ctest on a CI machine under its GPU lock.
#   ci/test.sh BUILD_DIR            fail when the tests cannot run
#   ci/test.sh BUILD_DIR may-defer  exit 75 when others use the GPU, so CI can go elsewhere
# A run needs AIG_GPU_MIN_FREE_MIB of free GPU memory (ci/runner/runner.sh sets it).
set -uo pipefail
build=$1 defer=${2:-} need=${AIG_GPU_MIN_FREE_MIB:-0}

busy() {
  if [[ $defer == may-defer ]]; then
    echo "::notice::this GPU is in use ($1); the tests go to another one"
    exit 75
  fi
  echo "::error::this GPU is in use ($1)"
  exit 1
}
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }

exec 9>>"${AIG_GPU_LOCK:-/tmp/aig-ge-gpu.lock}"
flock -w "${AIG_GPU_LOCK_WAIT:-300}" 9 || busy 'its lock is held'
# Tests skip without a CUDA device, which is right on a laptop but would let this job
# pass without testing anything: here a missing device fails the job.
probe=$build/tests/cuda_device_probe
[[ -x $probe ]] || { echo "::error::$probe was not built"; exit 1; }
free=$(free_mib) || { echo '::error::nvidia-smi failed'; exit 1; }
echo "GPU memory: $free MiB free, $need MiB needed"
((free >= need)) || busy "$free MiB free, $need MiB needed"
"$probe" || { echo "::error::no usable CUDA device (probe exit $?)"; exit 1; }

log=$(mktemp)
timeout 30m ctest --test-dir "$build" --output-on-failure --parallel 8 | tee "$log"
status=${PIPESTATUS[0]}
# Someone may have taken the memory while the tests ran. Without that, an allocation failure
# is the program's own.
if [[ $status != 0 ]] && grep -qi 'out of memory' "$log"; then
  free=$(free_mib) && ((free < need)) && busy "$free MiB free after an allocation failed"
fi
[[ $status == 0 ]] || exit 1
