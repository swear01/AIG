#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "aig/aig.hpp"

namespace aig {

// Read-only structural hash of the snapshot: (fanin0, fanin1) -> lowest node ID.
class StructHash {
 public:
  void build(const Aig& g) {
    std::size_t cap = 16;
    while (cap < 2 * static_cast<std::size_t>(g.num_ands())) cap <<= 1;
    mask_ = cap - 1;
    keys_.assign(cap, kEmpty);
    vals_.assign(cap, 0);
    for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) {
      const std::uint64_t key = pack(g.fanin0[id], g.fanin1[id]);
      std::size_t i = slot(key);
      while (keys_[i] != kEmpty && keys_[i] != key) i = (i + 1) & mask_;
      if (keys_[i] == kEmpty) {
        keys_[i] = key;
        vals_[i] = id;
      }
    }
  }
  NodeId find(Lit a, Lit b) const {
    const std::uint64_t key = pack(a, b);
    std::size_t i = slot(key);
    while (keys_[i] != kEmpty) {
      if (keys_[i] == key) return vals_[i];
      i = (i + 1) & mask_;
    }
    return ~NodeId{0};
  }

 private:
  static constexpr std::uint64_t kEmpty = ~std::uint64_t{0};
  static std::uint64_t pack(Lit a, Lit b) {
    if (a > b) std::swap(a, b);
    return (static_cast<std::uint64_t>(a) << 32) | b;
  }
  std::size_t slot(std::uint64_t key) const {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    return static_cast<std::size_t>(key) & mask_;
  }
  std::vector<std::uint64_t> keys_;
  std::vector<NodeId> vals_;
  std::size_t mask_ = 0;
};

}  // namespace aig
