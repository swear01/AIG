#pragma once

#include <cub/block/block_radix_sort.cuh>

#include "internal.cuh"

namespace aig::gpu::detail {

// Keep adjacent roots with similar two-level cuts in the same warp.
// This is only a scheduling key; the full evaluator still visits every root.
template <class View>
__device__ unsigned root_key(View g, NodeId root) {
  // The evaluator skips unused roots before reading either fanin.
  if (!g.fanout[root]) return 0;
  const auto kind = [&](NodeId n) {
    if (n < g.first_and) return 0u;
    return g.fanout[n] == 1 ? 3u : g.fanout[n] == 2 ? 2u : 1u;
  };
  const auto branch = [&](NodeId n) {
    if (n < g.first_and) return 0u;
    const auto a = kind(g.fanin0[n] >> 1), b = kind(g.fanin1[n] >> 1);
    return (kind(n) << 4) | (max(a, b) << 2) | min(a, b);
  };
  const auto a = branch(g.fanin0[root] >> 1), b = branch(g.fanin1[root] >> 1);
  return (max(a, b) << 12) | (min(a, b) << 6) | min(g.level[root], 63u);
}

constexpr unsigned kBinThreads = 256;
constexpr unsigned kBinItems = 16;
constexpr unsigned kBinRoots = kBinThreads * kBinItems;

template <class View>
__global__ void order_roots(View g, const NodeId* list, unsigned count, NodeId* order) {
  // The key uses 18 bits. Low bits break ties by input position and padding sorts last.
  static_assert(kBinRoots < (1u << (32 - 18)));
  using Sort = cub::BlockRadixSort<unsigned, kBinThreads, kBinItems>;
  __shared__ typename Sort::TempStorage temp;
  unsigned keys[kBinItems];
  const unsigned start = blockIdx.x * kBinRoots;
  const auto root_at = [&](unsigned i) {
    return list ? list[start + i] : g.first_and + start + i;
  };
#pragma unroll
  for (unsigned k = 0; k < kBinItems; ++k) {
    const unsigned i = k * kBinThreads + threadIdx.x;
    keys[k] = start + i < count ? root_key(g, root_at(i)) * kBinRoots + i : ~0u;
  }
  // Each real key includes its input position, so the order CUB sees before
  // sorting is immaterial. Load across lanes and store by striped output rank.
  Sort(temp).SortBlockedToStriped(keys);
#pragma unroll
  for (unsigned k = 0; k < kBinItems; ++k) {
    const unsigned i = k * kBinThreads + threadIdx.x;
    if (start + i < count) order[start + i] = root_at(keys[k] % kBinRoots);
  }
}

template <class View>
Status group_roots(View graph, const NodeId* list, unsigned count, NodeId* order,
                   cudaStream_t stream) {
  const auto groups = (count + kBinRoots - 1) / kBinRoots;
  order_roots<<<groups, kBinThreads, 0, stream>>>(graph, list, count, order);
  return check(cudaGetLastError(), "order GPU search roots");
}

}  // namespace aig::gpu::detail
