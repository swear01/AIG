// Checks the C++23 library features and OpenMP the project relies on.
#include <cstdio>
#include <expected>
#include <omp.h>
#include <print>
#include <ranges>
#include <vector>

namespace {

std::expected<int, const char*> halve(int x) {
  if (x % 2 != 0) return std::unexpected("odd");
  return x / 2;
}

}  // namespace

int main() {
  int failures = 0;
  if (halve(8) != 4 || halve(3).has_value()) {
    std::println(stderr, "std::expected mismatch");
    ++failures;
  }
  auto squares = std::views::iota(1, 5) | std::views::transform([](int v) { return v * v; });
  std::vector<int> got(squares.begin(), squares.end());
  if (got != std::vector<int>{1, 4, 9, 16}) {
    std::println(stderr, "ranges mismatch");
    ++failures;
  }
#ifndef _OPENMP
  std::println(stderr, "OpenMP is not enabled for this translation unit");
  ++failures;
#endif
  long sum = 0;
#pragma omp parallel for reduction(+ : sum)
  for (int i = 1; i <= 1000; ++i) sum += i;
  if (sum != 500500) {
    std::println(stderr, "OpenMP reduction mismatch: {}", sum);
    ++failures;
  }
  std::println("toolchain ok, omp max threads {}", omp_get_max_threads());
  return failures == 0 ? 0 : 1;
}
