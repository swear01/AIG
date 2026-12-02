#include "rwr/rwr.hpp"

#include <cassert>
#include <cstddef>

namespace aig::rwr {
namespace detail {

struct SubgraphRec {
  std::uint16_t first;
  std::uint8_t count;
  std::uint8_t root;
};

#include "rwr_lib.inc"

static_assert(kClassFirst[kNumClasses] == kNumSubgraphs);
static_assert([] {
  for (const SubgraphRec& r : kSubgraphRecs)
    if (r.count > kMaxSubgraphNodes || r.first + r.count > kNumSubgraphNodes) return false;
  return true;
}());

inline constexpr std::array<Subgraph, kNumSubgraphs> kSubgraphs = [] {
  std::array<Subgraph, kNumSubgraphs> out{};
  for (std::size_t i = 0; i < kNumSubgraphs; ++i) {
    const SubgraphRec& r = kSubgraphRecs[i];
    out[i] = Subgraph{std::span<const SubgraphNode>(kSubgraphNodes + r.first, r.count), r.root};
  }
  return out;
}();

}  // namespace detail

NpnInfo npn_lookup(std::uint16_t truth) noexcept {
  const std::uint32_t e = detail::kNpnTable[truth];
  return NpnInfo{static_cast<std::uint8_t>(e & 0xFF), static_cast<std::uint8_t>((e >> 8) & 0xFF),
                 static_cast<std::uint8_t>((e >> 16) & 0xFF)};
}

const std::array<std::uint8_t, 4>& permutation(std::uint8_t perm) noexcept {
  assert(perm < kNumPerms);
  return detail::kPerms4[perm];
}

std::uint16_t class_truth(std::uint8_t cls) noexcept {
  assert(cls < kNumClasses);
  return detail::kClassTruth[cls];
}

std::span<const Subgraph> class_subgraphs(std::uint8_t cls) noexcept {
  if (cls >= kNumClasses) return {};
  const std::size_t b = detail::kClassFirst[cls];
  const std::size_t e = detail::kClassFirst[cls + 1];
  return std::span<const Subgraph>(detail::kSubgraphs.data() + b, e - b);
}

std::uint16_t subgraph_truth(const Subgraph& g) noexcept {
  assert(g.nodes.size() <= kMaxSubgraphNodes);
  std::array<std::uint16_t, kSubgraphFirstNode + kMaxSubgraphNodes> val{};
  val[kSubgraphConstIndex] = 0;
  for (int i = 0; i < 4; ++i) val[kSubgraphFirstInput + i] = kVarTruth[i];
  auto lit = [&](std::uint8_t l) -> std::uint16_t {
    assert((l >> 1) < val.size());
    const std::uint16_t v = val[l >> 1];
    return (l & 1u) ? static_cast<std::uint16_t>(~v) : v;
  };
  std::size_t idx = kSubgraphFirstNode;
  for (const SubgraphNode& n : g.nodes) val[idx++] = lit(n.lit0) & lit(n.lit1);
  return lit(g.root);
}

}  // namespace aig::rwr
