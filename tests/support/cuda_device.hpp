#pragma once
// Tests that need a CUDA device skip cleanly on machines without one (CI runners).

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime_api.h>

namespace aig::test {

// ctest SKIP_RETURN_CODE of the tests that need a device.
inline constexpr int kSkipNoDevice = 77;

inline bool has_cuda_device() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

inline void skip_without_cuda_device() {
  if (has_cuda_device()) return;
  std::puts("skipped: no CUDA device");
  std::exit(kSkipNoDevice);
}

}  // namespace aig::test
