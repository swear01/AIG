// Exits 0 when a CUDA device is present, 77 when there is none, 1 when the query fails.
#include "cuda_device.hpp"

int main() {
  switch (aig::test::cuda_device_state()) {
    case aig::test::DeviceState::present: return 0;
    case aig::test::DeviceState::absent: return aig::test::kSkipNoDevice;
    case aig::test::DeviceState::error: return 1;
  }
  return 1;
}
