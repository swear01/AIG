#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define AIG_CAPACITY_HD __host__ __device__
#else
#define AIG_CAPACITY_HD
#endif

namespace aig::gpu {

// Whether `count` slots starting at `base` end at or before `capacity`. The sum is never
// formed, so a base near 2^32 cannot wrap around to a small end.
AIG_CAPACITY_HD constexpr bool fits_capacity(std::uint32_t base, std::uint32_t count,
                                             std::uint32_t capacity) {
  return count <= capacity && base <= capacity - count;
}

}  // namespace aig::gpu
