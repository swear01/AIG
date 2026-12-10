// Linked into every test that needs a CUDA device. Without one the test exits with
// kSkipNoDevice before main, and ctest reports it as skipped (SKIP_RETURN_CODE).
#include "cuda_device.hpp"

namespace {
[[maybe_unused]] const bool kChecked = [] {
  aig::test::skip_without_cuda_device();
  return true;
}();
}  // namespace
