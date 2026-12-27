#!/usr/bin/env bash
# ci/test.sh with stub nvidia-smi and ctest: when it defers to another GPU, and that failing
# tests are never taken for a busy GPU.
set -uo pipefail
script=$1
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
mkdir -p "$dir/bin" "$dir/build/tests"
export PATH="$dir/bin:$PATH" STUB=$dir AIG_GPU_LOCK=$dir/lock AIG_GPU_LOCK_WAIT=0 AIG_GPU_MIN_FREE_MIB=6000
# Each call of nvidia-smi prints the next line of ./free.
cat > "$dir/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
head -1 "$STUB/free"; sed -i 1d "$STUB/free"
EOF
cat > "$dir/bin/ctest" <<'EOF'
#!/usr/bin/env bash
cat "$STUB/output"; exit "$(cat "$STUB/status")"
EOF
printf '#!/bin/sh\nexit 0\n' > "$dir/build/tests/cuda_device_probe"
chmod +x "$dir/bin/"* "$dir/build/tests/cuda_device_probe"
fail=0
check() {  # description, expected exit code, free values, ctest status, ctest output, mode
  printf '%s\n' $3 > "$dir/free"; echo "$4" > "$dir/status"; echo "$5" > "$dir/output"
  bash "$script" "$dir/build" ${6:-} > "$dir/out" 2>&1
  local got=$?
  [[ $got == "$2" ]] || { echo "FAIL: $1: exit $got"; sed 's/^/  /' "$dir/out"; fail=1; }
}
check 'pass'                         0 7000 0 ok may-defer
check 'too little memory'           75 5999 0 ok may-defer
check 'too little, nowhere to go'    1 5999 0 ok
check 'failing tests'                1 '7000 7000' 8 'Failed' may-defer
check 'failing tests, memory taken'  1 '7000 100' 8 'Failed' may-defer
check 'memory taken while testing'  75 '7000 100' 8 'cudaMalloc: out of memory' may-defer
check 'the program uses too much'    1 '7000 7000' 8 'cudaMalloc: out of memory' may-defer
# 75 is reserved for a busy GPU, whatever ctest returns.
check 'ctest exits 75'               1 7000 75 '' may-defer
exec 8>>"$dir/lock"; flock 8
check 'locked'                      75 7000 0 ok may-defer
exec 8>&-
printf '#!/bin/sh\nexit 77\n' > "$dir/build/tests/cuda_device_probe"
check 'no device'                    1 7000 0 ok may-defer
exit $fail
