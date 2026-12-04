#pragma once

#include <algorithm>
#include <cub/device/device_scan.cuh>

#include "commit.cuh"
#include "internal.cuh"

namespace aig::gpu::detail {
namespace {

__device__ bool balance_inlined(Lit parent) {
  return parent != 0 && parent != kLitInvalid;
}

__global__ void link_balance_parents(AigView graph, Lit* parents, NodeId begin,
                                     std::uint32_t ands, std::uint32_t pos) {
  const auto i = thread_index();
  const auto parent = begin + i;
  const auto link = [&](Lit lit, Lit edge) {
    const auto child = lit >> 1;
    if (child < graph.first_and) return;
    if ((lit & 1u) || edge == kLitInvalid || atomicCAS(parents + child, 0u, edge) != 0)
      atomicExch(parents + child, kLitInvalid);
  };
  if (i < ands) {
    link(graph.fanin0[parent], parent << 1);
    link(graph.fanin1[parent], (parent << 1) | 1u);
  }
  if (i < pos) link(graph.pos[i], kLitInvalid);
}

struct OrderedBalanceWalk {
  AigView graph;
  const Lit* parents;
  NodeId root;
  NodeId node;
  bool right = false;

  // The sole-use parent link stores which fanin to resume after a subtree.
  __device__ Lit next_leaf() {
    while (node) {
      const Lit lit = right ? graph.fanin1[node] : graph.fanin0[node];
      if (balance_inlined(parents[lit >> 1])) {
        node = lit >> 1;
        right = false;
        continue;
      }
      while (right && node != root) {
        const Lit parent = parents[node];
        node = parent >> 1;
        right = (parent & 1u) != 0;
      }
      if (right) node = 0;
      right = true;
      return lit;
    }
    return kLitInvalid;
  }
};

__global__ void count_ordered_balance_leaves(AigView graph, const Lit* parents,
                                              std::uint32_t* counts) {
  const auto node = thread_index();
  if (node > graph.node_count) return;
  std::uint32_t count = 0;
  if (node >= graph.first_and && node < graph.node_count && !balance_inlined(parents[node]) &&
      (balance_inlined(parents[graph.fanin0[node] >> 1]) ||
       balance_inlined(parents[graph.fanin1[node] >> 1]))) {
    OrderedBalanceWalk walk{graph, parents, node, node};
    while (walk.next_leaf() != kLitInvalid) ++count;
  }
  counts[node] = count;
}

__global__ void collect_ordered_balance_leaves(AigView graph, const Lit* parents,
                                                const std::uint32_t* offsets, Lit* leaves) {
  const auto root = graph.first_and + thread_index();
  if (root >= graph.node_count || offsets[root] == offsets[root + 1]) return;
  OrderedBalanceWalk walk{graph, parents, root, root};
  for (auto i = offsets[root]; i < offsets[root + 1]; ++i) leaves[i] = walk.next_leaf();
}

}  // namespace

inline Status link_balance_range(AigView graph, Lit* parents, NodeId begin,
                                 std::uint32_t ands, std::uint32_t pos) {
  if (const auto items = std::max(ands, pos)) {
    link_balance_parents<<<blocks(items), kBlockSize>>>(graph, parents, begin, ands, pos);
    return check(cudaGetLastError(), "link GPU balance parents");
  }
  return {};
}

template <typename LinkParents>
Status prepare_balance(AigView graph, WordBuffer& scratch, WordBuffer& scan,
                        BalanceView& plan, std::uint32_t& leaf_count, LinkParents link) {
  plan = {};
  leaf_count = 0;
  if (!graph.first_and || graph.first_and > graph.node_count)
    return std::unexpected("GPU balance requires a valid device graph");
  const auto ands = graph.node_count - graph.first_and;
  if (!ands) return {};
  if (graph.node_count > (kMaxNodeId >> 1))
    return std::unexpected("GPU balance exceeds commit node capacity");

  const auto nodes = std::size_t{graph.node_count};
  const auto offset_count = graph.node_count + 1;
  // The recorded trees partition their ANDs. Each owns at least two ANDs
  // and contributes one more leaf than owned ANDs.
  if (auto status = scratch.reserve(nodes + 2 * std::size_t{offset_count} + 3 * std::size_t{ands});
      !status) return status;
  auto* parents = scratch.data();
  auto* counts = parents + nodes;
  auto* offsets = counts + offset_count;
  auto* leaves = offsets + offset_count;

  if (auto status = check(cudaMemsetAsync(parents, 0, nodes * sizeof(Lit)),
                          "clear GPU balance parents"); !status) return status;
  if (auto status = link(parents); !status) return status;
  count_ordered_balance_leaves<<<blocks(offset_count), kBlockSize>>>(graph, parents, counts);
  if (auto status = check(cudaGetLastError(), "count GPU balance leaves"); !status) return status;

  std::size_t bytes = 0;
  if (auto status = check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, counts, offsets, offset_count),
                          "size GPU balance leaf scan"); !status) return status;
  if (auto status = scan.reserve((bytes + sizeof(Lit) - 1) / sizeof(Lit)); !status) return status;
  if (auto status = check(cub::DeviceScan::ExclusiveSum(scan.data(), bytes, counts, offsets,
                                                      offset_count),
                          "scan GPU balance leaves"); !status) return status;
  if (auto status = copy_and_wait(&leaf_count, offsets + nodes, sizeof(leaf_count),
                                  cudaMemcpyDeviceToHost, nullptr); !status || !leaf_count)
    return status;
  plan = {parents, offsets, leaves, leaves + leaf_count};
  collect_ordered_balance_leaves<<<blocks(ands), kBlockSize>>>(graph, parents, offsets, leaves);
  return check(cudaGetLastError(), "collect GPU balance leaves");
}

}  // namespace aig::gpu::detail
