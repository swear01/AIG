#pragma once

#include "aig/aig.hpp"

#ifdef __CUDACC__
#define AIG_FACTOR_HOST_DEVICE __host__ __device__
#else
#define AIG_FACTOR_HOST_DEVICE
#endif

namespace aig {

// Outside the range of enumerated CutSet slots.
inline constexpr std::uint8_t kProductFactoringSlot = 255;
inline constexpr std::int32_t kProductFactoringGain = 2;

struct ProductFactoring {
  Lit common;
  Lit alternatives;
  NodeId left;
  NodeId right;
};

// Factor (a&b&c&d) | (a&b&e&f) when the two products are exclusive to
// this root and both inputs of (a&b) & ((c&d) | (e&f)) already exist.
template <class Lookup>
AIG_FACTOR_HOST_DEVICE inline bool find_product_factoring(
    const Lit* fanin0, const Lit* fanin1, const std::uint32_t* fanout,
    NodeId first_and, NodeId root, Lookup&& lookup, ProductFactoring& out) {
  const Lit x = fanin0[root], y = fanin1[root];
  const NodeId left = x >> 1, right = y >> 1;
  if ((x & y & 1u) == 0 || left < first_and || right < first_and ||
      fanout[left] != 1 || fanout[right] != 1)
    return false;

  const Lit left0 = fanin0[left], left1 = fanin1[left];
  const Lit right0 = fanin0[right], right1 = fanin1[right];
  if (((left0 | left1 | right0 | right1) & 1u) ||
      (left0 >> 1) < first_and || (left1 >> 1) < first_and ||
      (right0 >> 1) < first_and || (right1 >> 1) < first_and)
    return false;
  const Lit lhs[] = {fanin0[left0 >> 1], fanin1[left0 >> 1],
                     fanin0[left1 >> 1], fanin1[left1 >> 1]};
  const Lit rhs[] = {fanin0[right0 >> 1], fanin1[right0 >> 1],
                     fanin0[right1 >> 1], fanin1[right1 >> 1]};
  Lit common[2], left_only[2], right_only[2];
  unsigned shared = 0, unique = 0, used = 0;
  for (Lit leaf : lhs) {
    unsigned j = 0;
    while (j < 4 && (leaf != rhs[j] || (used & (1u << j)))) ++j;
    if (j < 4) {
      if (shared == 2) return false;
      common[shared++] = leaf;
      used |= 1u << j;
    } else {
      if (unique == 2) return false;
      left_only[unique++] = leaf;
    }
  }
  unsigned dst = 0;
  for (unsigned j = 0; j < 4; ++j)
    if (!(used & (1u << j))) right_only[dst++] = rhs[j];

  constexpr NodeId missing = ~NodeId{0};
  // The pairs use only leaves below the root. Their ANDs and the disjunction
  // can have IDs above the root without depending on it.
  const auto find = [&](Lit a, Lit b) {
    const auto id = a < b ? lookup(a, b) : lookup(b, a);
    return id == root || id == left || id == right ? missing : id;
  };
  const auto common_id = find(common[0], common[1]);
  if (common_id == missing) return false;
  const auto left_id = find(left_only[0], left_only[1]);
  const auto right_id = find(right_only[0], right_only[1]);
  if (left_id == missing || right_id == missing) return false;
  const auto both_false = find((left_id << 1) | 1u, (right_id << 1) | 1u);
  if (both_false == missing) return false;

  out = {common_id << 1, (both_false << 1) | 1u, left, right};
  return true;
}

}  // namespace aig

#undef AIG_FACTOR_HOST_DEVICE
