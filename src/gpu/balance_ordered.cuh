#pragma once

#include <algorithm>
#include <cub/device/device_scan.cuh>

#include "commit.cuh"
#include "internal.cuh"
#include "tiles.cuh"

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

// What the leaf count found.
constexpr std::uint32_t kTreeFound = 1;      // a tree of more than one AND
constexpr std::uint32_t kTreeOversized = 2;  // a tree that no replacement record can hold
constexpr std::uint32_t kTreeWide = 4;       // a tree of more than kLocalBalanceLeaves leaves

struct OrderedBalanceWalk {
  AigView graph;
  const Lit* parents;
  NodeId root;
  NodeId node;
  bool right = false;
  std::uint32_t ands = 1;  // reached so far

  // A tree has one leaf more than ANDs.
  __device__ bool wide() const { return ands >= kLocalBalanceLeaves; }

  // The sole-use parent link stores which fanin to resume after a subtree. Ends early once
  // the tree is known to be wide.
  __device__ Lit next_leaf() {
    while (node) {
      const Lit lit = right ? graph.fanin1[node] : graph.fanin0[node];
      if (balance_inlined(parents[lit >> 1])) {
        node = lit >> 1;
        right = false;
        ++ands;
        if (wide()) return kLitInvalid;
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

// The leaves of each tree of more than one AND, at its root. A wide tree gets kWideCount, which
// count_wide_leaves adds to.
constexpr std::uint32_t kWideCount = 0x80000000u;

__global__ void count_ordered_balance_leaves(AigView graph, const Lit* parents,
                                              std::uint32_t* counts, std::uint32_t* found) {
  const auto node = thread_index();
  if (node > graph.node_count) return;
  std::uint32_t count = 0;
  if (node >= graph.first_and && node < graph.node_count && !balance_inlined(parents[node]) &&
      (balance_inlined(parents[graph.fanin0[node] >> 1]) ||
       balance_inlined(parents[graph.fanin1[node] >> 1]))) {
    OrderedBalanceWalk walk{graph, parents, node, node};
    while (walk.next_leaf() != kLitInvalid) ++count;
    std::uint32_t seen = kTreeFound;
    if (walk.wide()) {
      count = kWideCount;
      seen |= kTreeOversized | kTreeWide;
    } else if (count > rwr::kMaxSubgraphNodes + 1) {
      seen |= kTreeOversized;
    }
    if ((DeviceAtomic(*found).load(cuda::memory_order_relaxed) & seen) != seen)
      atomicOr(found, seen);
  }
  counts[node] = count;
}

__global__ void link_tree_nodes(AigView graph, const Lit* parents, NodeId* tree) {
  const auto i = thread_index();
  if (i >= graph.node_count - graph.first_and) return;
  const auto node = graph.first_and + i;
  tree[i] = balance_inlined(parents[node]) ? parents[node] >> 1 : node;
}

// Shortens every link to the root. Links only ever move up their own tree, so a thread can
// follow whatever the others have written.
__global__ void find_tree_roots(AigView graph, NodeId* tree) {
  const auto i = thread_index();
  if (i >= graph.node_count - graph.first_and) return;
  auto own = DeviceAtomic(tree[i]);
  for (auto up = own.load(cuda::memory_order_relaxed);;) {
    const auto next = DeviceAtomic(tree[up - graph.first_and]).load(cuda::memory_order_relaxed);
    if (next == up) return;
    up = next;
    own.store(up, cuda::memory_order_relaxed);
  }
}

__device__ std::uint32_t boundary_fanins(AigView graph, const Lit* parents, NodeId node) {
  return !balance_inlined(parents[graph.fanin0[node] >> 1]) +
         !balance_inlined(parents[graph.fanin1[node] >> 1]);
}

__global__ void count_wide_leaves(AigView graph, const Lit* parents, const NodeId* tree,
                                  std::uint32_t* counts) {
  const auto i = thread_index();
  if (i >= graph.node_count - graph.first_and) return;
  // The mark stays while other nodes add to the count.
  if (!(DeviceAtomic(counts[tree[i]]).load(cuda::memory_order_relaxed) & kWideCount)) return;
  if (const auto leaves = boundary_fanins(graph, parents, graph.first_and + i))
    atomicAdd(counts + tree[i], leaves);
}

__global__ void finish_wide_counts(AigView graph, std::uint32_t* counts) {
  const auto i = thread_index();
  if (i >= graph.node_count - graph.first_and) return;
  const auto count = counts[graph.first_and + i];
  if (count & kWideCount) counts[graph.first_and + i] = count & ~kWideCount;
}

// Every node of a wide tree writes its own leaves, in no order: the rebuild sorts them. The
// link of a wide root counts the words taken in its segment; no other node reads it here.
__global__ void collect_ordered_balance_leaves(AigView graph, BalanceView plan) {
  const auto i = thread_index();
  if (i >= graph.node_count - graph.first_and) return;
  const auto node = graph.first_and + i;
  const auto* offsets = plan.offsets;
  auto* leaves = plan.leaves;
  const bool inlined = balance_inlined(plan.parents[node]);
  if (inlined && !plan.tree) return;
  const auto root = inlined ? plan.tree[i] : node;
  const auto begin = offsets[root], end = offsets[root + 1];
  if (end - begin > kLocalBalanceLeaves) {
    const auto count = boundary_fanins(graph, plan.parents, node);
    if (!count) return;
    auto at = begin + (atomicAdd(plan.tree + (root - graph.first_and), count) - root);
    for (const auto lit : {graph.fanin0[node], graph.fanin1[node]}) {
      if (!balance_inlined(plan.parents[lit >> 1])) leaves[at++] = lit;
    }
    return;
  }
  if (inlined || begin == end) return;
  OrderedBalanceWalk walk{graph, plan.parents, root, root};
  auto latest = begin;
  for (auto k = begin; k < end; ++k) {
    const auto leaf = walk.next_leaf();
    leaves[k] = leaf;
    if (leaf > leaves[latest]) latest = k;
  }
  // Check the latest boundary first so waiting trees avoid reloading ready leaves.
  const auto first = leaves[begin];
  leaves[begin] = leaves[latest];
  leaves[latest] = first;
}

// Fills `tree` with the root of every AND's tree.
inline Status link_trees(AigView graph, const Lit* parents, NodeId* tree) {
  const auto grid = blocks(graph.node_count - graph.first_and);
  link_tree_nodes<<<grid, kBlockSize>>>(graph, parents, tree);
  find_tree_roots<<<grid, kBlockSize>>>(graph, tree);
  return check(cudaGetLastError(), "link GPU balance trees");
}

}  // namespace

// Fills the leaf segments of a prepared plan. A rebuild uses the segment of a tree with
// many leaves as its sort space, so the leaves are collected again before a plan is replayed.
// `linked`: the tree roots are already in place. A rebuild and a collection overwrite them.
inline Status collect_balance_leaves(AigView graph, const BalanceView& plan, bool linked = false) {
  if (!plan.leaves) return {};
  if (plan.tree && !linked) {
    if (auto status = link_trees(graph, plan.parents, plan.tree); !status) return status;
  }
  collect_ordered_balance_leaves<<<blocks(graph.node_count - graph.first_and), kBlockSize>>>(
      graph, plan);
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
// argument until it returns. `trees` tells whether any tree has more than one AND.
template <typename LinkParents>
Status prepare_balance(AigView graph, WordBuffer& scratch, WordBuffer& scan,
                        BalanceView& plan, bool& trees, bool& oversized,
                        std::size_t spare_words, LinkParents link) {
  plan = {};
  trees = false;
  oversized = false;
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
  if (auto status = check(cudaMemsetAsync(flag, 0, sizeof(*flag)), "clear balance tree flags");
      !status) return status;
  count_ordered_balance_leaves<<<blocks(offset_count), kBlockSize>>>(graph, parents, offsets, flag);
  if (auto status = check(cudaGetLastError(), "count GPU balance leaves"); !status) return status;

  std::uint32_t found = 0;
  if (auto status = copy_and_wait(&found, flag, sizeof(found), cudaMemcpyDeviceToHost, nullptr);
      !status) return status;
  trees = found & kTreeFound;
  oversized = found & kTreeOversized;
  // Small trees take the candidate path, which builds its own leaf lists.
  if (!oversized) return {};

  // The leaves take at most half of the words behind them, and the tree roots the last third
  // until the rebuild uses the upper half as work space.
  auto* tree = found & kTreeWide ? leaves + 2 * std::size_t{ands} : nullptr;
  if (tree) {
    if (auto status = link_trees(graph, parents, tree); !status) return status;
    count_wide_leaves<<<blocks(ands), kBlockSize>>>(graph, parents, tree, offsets);
    finish_wide_counts<<<blocks(ands), kBlockSize>>>(graph, offsets);
    if (auto status = check(cudaGetLastError(), "count wide GPU balance trees"); !status)
      return status;
  }
  std::size_t bytes = 0;
  if (auto status = check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, offsets, offsets, offset_count),
                          "size GPU balance leaf scan"); !status) return status;
  if (auto status = scan.reserve((bytes + sizeof(Lit) - 1) / sizeof(Lit)); !status) return status;
  if (auto status = check(cub::DeviceScan::ExclusiveSum(scan.data(), bytes, offsets, offsets,
                                                      offset_count),
                          "scan GPU balance leaves"); !status) return status;
  plan = {parents, offsets, leaves, leaves + ands + ands / 2, tree};
  return collect_balance_leaves(graph, plan, true);
}

}  // namespace aig::gpu::detail
