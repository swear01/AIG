#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <span>
#include <vector>

#include "aig/aig.hpp"

namespace aig {

// Follow-up batches are relatively cheap on small graphs or narrow graphs
// that still have enough parallel work for several competing cuts.
inline constexpr unsigned kSmallFrontierBatches = 2;
inline constexpr unsigned kSmallFrontierHops = 4;

inline bool small_frontier(std::uint32_t ands, std::uint32_t depth) {
  return ands < 1000 && std::uint64_t{32} * depth >= ands;
}

inline bool narrow_frontier(std::uint32_t ands, std::uint32_t depth) {
  if (depth < 1024 || ands >= 65536) return false;
  const auto width = ands / depth;
  return width >= 8 && width <= 32;
}

class AffectedRoots {
 public:
  // Both graphs are compact topological AIGs with the same inputs. The mapping
  // includes phase and uses kLitInvalid for old nodes removed during cleanup.
  // The returned mask is indexed by node ID in `after` and expires on update.
  std::span<const std::uint8_t> update(const Aig& before, const Aig& after,
                                       std::span<const Lit> old_to_new,
                                       std::span<const std::uint32_t> old_fanout,
                                       std::uint8_t fanout_hops) {
    assert(before.first_and() == after.first_and());
    assert(old_to_new.size() == before.num_nodes());
    assert(old_fanout.size() == before.num_nodes());
    const auto first = after.first_and();
    const auto end = after.num_nodes();
    fanout_.assign(end, 0);
    for (NodeId id = first; id < end; ++id) {
      ++fanout_[lit_id(after.fanin0[id])];
      ++fanout_[lit_id(after.fanin1[id])];
    }
    for (const Lit po : after.pos) ++fanout_[lit_id(po)];

    constexpr std::uint8_t unmatched = 0, unchanged = 1, affected = 2;
    mask_.assign(end, unmatched);
    const auto remap = [&](Lit lit) {
      const auto mapped = old_to_new[lit_id(lit)];
      return mapped == kLitInvalid ? mapped : lit_not_cond(mapped, lit_is_complement(lit));
    };
    const auto mark = [&](Lit lit) {
      if (lit != kLitInvalid && lit_id(lit) >= first) mask_[lit_id(lit)] = affected;
    };
    for (NodeId id = first; id < before.num_nodes(); ++id) {
      const Lit root = old_to_new[id];
      const Lit old_left = before.fanin0[id], old_right = before.fanin1[id];
      const Lit left = remap(old_left), right = remap(old_right);
      const NodeId next = lit_id(root);
      const auto [lo, hi] = std::minmax(left, right);
      const bool same_shape = root != kLitInvalid && !lit_is_complement(root) && next >= first &&
                              after.fanin0[next] == lo && after.fanin1[next] == hi;
      if (!same_shape) {
        // Surviving inputs of removed or changed ANDs may now be cheaper to own.
        mark(left);
        mark(right);
        mark(root);
        continue;
      }
      const bool collapsed_input = (lit_id(old_left) >= first && lit_id(left) < first) ||
                                   (lit_id(old_right) >= first && lit_id(right) < first);
      if (collapsed_input || old_fanout[id] != fanout_[next]) mask_[next] = affected;
      else if (mask_[next] == unmatched) mask_[next] = unchanged;
    }

    // Store the remaining fanout distance in the mask. Topological order
    // ensures each fanin has already been converted to its final distance.
    assert(fanout_hops < 255);
    const auto seed = static_cast<std::uint8_t>(1 + fanout_hops);
    for (NodeId id = first; id < end; ++id) {
      if (mask_[id] != unchanged) {
        mask_[id] = seed;
        continue;
      }
      const auto distance = std::max(mask_[lit_id(after.fanin0[id])],
                                     mask_[lit_id(after.fanin1[id])]);
      mask_[id] = distance == 0 ? 0 : static_cast<std::uint8_t>(distance - 1);
    }
    return mask_;
  }

 private:
  std::vector<std::uint8_t> mask_;
  std::vector<std::uint32_t> fanout_;
};

}  // namespace aig
