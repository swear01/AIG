#pragma once
// Tests that need a CUDA device skip cleanly on machines without one (CI runners).

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime_api.h>

namespace aig::test {

// ctest SKIP_RETURN_CODE of the tests that need a device.
inline constexpr int kSkipNoDevice = 77;

enum class DeviceState { present, absent, error };

inline DeviceState cuda_device_state() {
  int count = 0;
  const auto status = cudaGetDeviceCount(&count);
  if (status == cudaSuccess) return count > 0 ? DeviceState::present : DeviceState::absent;
  // No device or no driver means skip; any other failure is a broken setup that must
  // fail rather than hide as a skip.
  if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver)
    return DeviceState::absent;
  std::fprintf(stderr, "CUDA device query failed: %s\n", cudaGetErrorString(status));
  return DeviceState::error;
}

inline bool has_cuda_device() { return cuda_device_state() == DeviceState::present; }

inline void skip_without_cuda_device() {
  switch (cuda_device_state()) {
    case DeviceState::present: return;
    case DeviceState::absent: std::puts("skipped: no CUDA device"); std::exit(kSkipNoDevice);
    case DeviceState::error: std::exit(1);
  }
}

}  // namespace aig::test
