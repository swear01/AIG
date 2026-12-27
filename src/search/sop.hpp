// Sums of products over few variables, shared by the depth moves.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace aig::search {

inline constexpr std::array<std::uint64_t, 6> kMasks{0xaaaaaaaaaaaaaaaaull, 0xccccccccccccccccull,
                                     0xf0f0f0f0f0f0f0f0ull, 0xff00ff00ff00ff00ull,
                                     0xffff0000ffff0000ull, 0xffffffff00000000ull};

// Level of the conjunction of signals at these levels, joining the earliest two first. Uses up
// the list.
inline int tree_level(std::vector<int>& levels) {
  if (levels.empty()) return 0;
  std::sort(levels.rbegin(), levels.rend());
  while (levels.size() > 1) {
    const int x = levels[levels.size() - 2] + 1;
    levels.resize(levels.size() - 2);
    levels.insert(std::upper_bound(levels.begin(), levels.end(), x, std::greater<>()), x);
  }
  return levels[0];
}

// Irredundant cover of a function between `on` and `upper` over variables below n
// (Minato-Morreale). The result is meaningless once there are more than `limit` cubes.
template <class Cube>
std::uint64_t cover(std::uint64_t on, std::uint64_t upper, int n, std::vector<Cube>& cubes, std::size_t limit) {
  if (!on || cubes.size() > limit) return 0;
  if (!~upper) {
    cubes.push_back({0, 0});
    return ~std::uint64_t{0};
  }
  const int v = n - 1, s = 1 << v;
  const auto half = [&](std::uint64_t t, int side) {
    const std::uint64_t x = side ? t & kMasks[v] : t & ~kMasks[v];
    return side ? x | x >> s : x | x << s;
  };
  const std::uint64_t on0 = half(on, 0), on1 = half(on, 1), up0 = half(upper, 0), up1 = half(upper, 1);
  const std::size_t first = cubes.size();
  const std::uint64_t c0 = cover(on0 & ~up1, up0, v, cubes, limit);
  const std::size_t second = cubes.size();
  const std::uint64_t c1 = cover(on1 & ~up0, up1, v, cubes, limit);
  const std::size_t third = cubes.size();
  for (std::size_t i = first; i < second; ++i) cubes[i].neg |= 1u << v;
  for (std::size_t i = second; i < third; ++i) cubes[i].pos |= 1u << v;
  const std::uint64_t c2 = cover((on0 & ~c0) | (on1 & ~c1), up0 & up1, v, cubes, limit);
  return ((c0 | c2) & ~kMasks[v]) | ((c1 | c2) & kMasks[v]);
}

}  // namespace aig::search
