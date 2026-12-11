// Allocation bounds of the GPU commit: a base near 2^32 must not wrap past the capacity.
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>

#include "gpu/capacity.hpp"

namespace {

using aig::gpu::fits_capacity;
constexpr auto kMax = std::numeric_limits<std::uint32_t>::max();

// The case the wrapped sum accepted: 0xFFFFFFF0 + 16 is 0 in 32 bits.
static_assert(!fits_capacity(0xFFFFFFF0u, 16, 100));
static_assert(!fits_capacity(0xFFFFFFF0u, 16, 0xFFFFFFF0u));
static_assert(!fits_capacity(kMax, 1, kMax));
static_assert(!fits_capacity(0, 101, 100));
static_assert(fits_capacity(84, 16, 100));
static_assert(!fits_capacity(85, 16, 100));
static_assert(fits_capacity(100, 0, 100));
static_assert(!fits_capacity(101, 0, 100));
static_assert(fits_capacity(kMax - 16, 16, kMax));

int failures = 0;

void expect(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "FAIL: %s\n", what);
  ++failures;
}

}  // namespace

int main() {
  // Every base and count around the top of the range against the 64-bit sum.
  for (std::uint64_t base = kMax - 40; base <= kMax; ++base) {
    for (std::uint32_t count = 0; count <= 40; ++count) {
      for (const std::uint32_t capacity : {0u, 16u, kMax - 20, kMax - 1, kMax}) {
        const bool exact = base + count <= capacity;
        if (fits_capacity(static_cast<std::uint32_t>(base), count, capacity) != exact) {
          std::fprintf(stderr, "base=%llu count=%u capacity=%u\n",
                       static_cast<unsigned long long>(base), count, capacity);
          expect(false, "fits_capacity matches the 64-bit sum");
        }
      }
    }
  }
  for (std::uint32_t base = 0; base <= 120; ++base)
    for (std::uint32_t count = 0; count <= 20; ++count)
      expect(fits_capacity(base, count, 100) == (base + count <= 100), "small range");
  return failures != 0;
}
