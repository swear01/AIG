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
  // The order check of an uploaded graph is still pending here, so a fanin can name
  // any node. Such an edge is skipped and the check rejects the graph.
  const auto link = [&](Lit lit, Lit edge, NodeId limit) {
    const auto child = lit >> 1;
    if (child < graph.first_and || child >= limit) return;
    if ((lit & 1u) || edge == kLitInvalid || atomicCAS(parents + child, 0u, edge) != 0)
      atomicExch(parents + child, kLitInvalid);
  };
  if (i < ands) {
    link(graph.fanin0[parent], parent << 1, parent);
    link(graph.fanin1[parent], (parent << 1) | 1u, parent);
  }
  if (i < pos) link(graph.pos[i], kLitInvalid, graph.node_count);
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
                                              std::uint32_t* counts, std::uint32_t* oversized) {
  const auto node = thread_index();
  if (node > graph.node_count) return;
  std::uint32_t count = 0;
  if (node >= graph.first_and && node < graph.node_count && !balance_inlined(parents[node]) &&
      (balance_inlined(parents[graph.fanin0[node] >> 1]) ||
       balance_inlined(parents[graph.fanin1[node] >> 1]))) {
    OrderedBalanceWalk walk{graph, parents, node, node};
    while (walk.next_leaf() != kLitInvalid) ++count;
  }
  if (count > rwr::kMaxSubgraphNodes + 1) atomicExch(oversized, 1u);
  counts[node] = count;
}

__global__ void collect_ordered_balance_leaves(AigView graph, const Lit* parents,
                                                const std::uint32_t* offsets, Lit* leaves) {
  const auto root = graph.first_and + thread_index();
  if (root >= graph.node_count || offsets[root] == offsets[root + 1]) return;
  OrderedBalanceWalk walk{graph, parents, root, root};
  const auto begin = offsets[root];
  auto latest = begin;
  for (auto i = begin; i < offsets[root + 1]; ++i) {
    const auto leaf = walk.next_leaf();
    leaves[i] = leaf;
    if (leaf > leaves[latest]) latest = i;
  }
  // Check the latest boundary first so waiting trees avoid reloading ready leaves.
  const auto first = leaves[begin];
  leaves[begin] = leaves[latest];
  leaves[latest] = first;
}

}  // namespace

// Fills the leaf segments of a prepared plan. A rebuild uses the segment of a tree with
// many leaves as its sort space, so the leaves are collected again before a plan is replayed.
inline Status collect_balance_leaves(AigView graph, const BalanceView& plan) {
  if (!plan.leaves) return {};
  collect_ordered_balance_leaves<<<blocks(graph.node_count - graph.first_and), kBlockSize>>>(
      graph, plan.parents, plan.offsets, plan.leaves);
  return check(cudaGetLastError(), "collect GPU balance leaves");
}

inline Status link_balance_range(AigView graph, Lit* parents, NodeId begin,
                                 std::uint32_t ands, std::uint32_t pos) {
  if (const auto items = std::max(ands, pos)) {
    link_balance_parents<<<blocks(items), kBlockSize>>>(graph, parents, begin, ands, pos);
    return check(cudaGetLastError(), "link GPU balance parents");
  }
  return {};
}

// `link` fills the parent links and may use `spare_words` words behind its second
// argument until it returns.
template <typename LinkParents>
Status prepare_balance(AigView graph, WordBuffer& scratch, WordBuffer& scan,
                        BalanceView& plan, std::uint32_t& leaf_count, std::uint32_t& oversized,
                        std::size_t spare_words, LinkParents link) {
  plan = {};
  leaf_count = 0;
  oversized = 0;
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
  const auto plan_words = std::size_t{offset_count} + 3 * std::size_t{ands} + 1;
  if (auto status = scratch.reserve(nodes + std::max(plan_words, spare_words)); !status)
    return status;
  auto* parents = scratch.data();
  auto* offsets = parents + nodes;  // scan leaf counts in place
  auto* flag = offsets + offset_count;
  auto* leaves = flag + 1;

  if (auto status = check(cudaMemsetAsync(parents, 0, nodes * sizeof(Lit)),
                          "clear GPU balance parents"); !status) return status;
  if (auto status = link(parents, offsets); !status) return status;
  if (auto status = check(cudaMemsetAsync(flag, 0, sizeof(*flag)), "clear oversized balance flag");
      !status) return status;
  count_ordered_balance_leaves<<<blocks(offset_count), kBlockSize>>>(graph, parents, offsets, flag);
  if (auto status = check(cudaGetLastError(), "count GPU balance leaves"); !status) return status;

  std::size_t bytes = 0;
  if (auto status = check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, offsets, offsets, offset_count),
                          "size GPU balance leaf scan"); !status) return status;
  if (auto status = scan.reserve((bytes + sizeof(Lit) - 1) / sizeof(Lit)); !status) return status;
  if (auto status = check(cub::DeviceScan::ExclusiveSum(scan.data(), bytes, offsets, offsets,
                                                      offset_count),
                          "scan GPU balance leaves"); !status) return status;
  std::uint32_t tree_stats[2];
  if (auto status = copy_and_wait(tree_stats, offsets + nodes, sizeof(tree_stats),
                                  cudaMemcpyDeviceToHost, nullptr); !status)
    return status;
  leaf_count = tree_stats[0];
  oversized = tree_stats[1];
  // Small trees take the candidate path, which builds its own leaf lists.
  if (!oversized) return {};
  plan = {parents, offsets, leaves, leaves + leaf_count};
  return collect_balance_leaves(graph, plan);
}

}  // namespace aig::gpu::detail
