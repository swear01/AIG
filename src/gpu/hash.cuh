#pragma once

#include "internal.cuh"

namespace aig::gpu::detail {

using HashKey = unsigned long long;
constexpr HashKey kEmpty = ~HashKey{0};

struct HashView {
  HashKey* keys;
  NodeId* ids;
  std::size_t mask;

  __device__ static HashKey key(Lit a, Lit b) {
    return (static_cast<HashKey>(a) << 32) | b;
  }

  __device__ std::size_t slot(HashKey k) const {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return k & mask;
  }

  __device__ NodeId find(Lit a, Lit b) const {
    const auto k = key(a, b);
    auto s = slot(k);
    // A probe visits every slot at most once, even if no slot is empty.
    for (std::size_t probes = 0; probes <= mask && keys[s] != kEmpty; ++probes, s = (s + 1) & mask) {
      if (keys[s] == k) return ids[s];
    }
    return ~NodeId{0};
  }
};

static __global__ void build_hash(AigView g, HashView hash) {
  const auto i = thread_index();
  if (i >= g.node_count - g.first_and) return;
  const NodeId id = g.first_and + i;
  const Lit a = g.fanin0[id], b = g.fanin1[id];
  const auto key = HashView::key(min(a, b), max(a, b));
  for (auto s = hash.slot(key);; s = (s + 1) & hash.mask) {
    const auto prior = atomicCAS(&hash.keys[s], kEmpty, key);
    if (prior == kEmpty || prior == key) {
      atomicMin(&hash.ids[s], id);
      return;
    }
  }
}

static inline Status prepare_hash(AigView g, WordBuffer& storage, HashView& hash,
                           cudaStream_t stream, bool reuse) {
  const auto ands = g.node_count - g.first_and;
  std::size_t cap = 16;
  while (cap < 2 * std::size_t{ands}) cap *= 2;
  const auto hash_words = 3 * cap;
  if (auto status = storage.reserve(hash_words); !status) return status;
  hash = {reinterpret_cast<HashKey*>(storage.data()), storage.data() + 2 * cap, cap - 1};
  if (reuse) return {};
  if (auto status = check(cudaMemsetAsync(storage.data(), 0xff,
          hash_words * sizeof(*storage.data()), stream), "initialize GPU structural hash");
      !status) return status;
  build_hash<<<blocks(ands), kBlockSize, 0, stream>>>(g, hash);
  return check(cudaGetLastError(), "build_hash");
}

}  // namespace aig::gpu::detail
