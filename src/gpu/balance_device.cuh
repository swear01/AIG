#pragma once

#include <algorithm>
#include <bit>

#include "gpu/evaluate.hpp"
#include "internal.cuh"
#include "selection.cuh"

namespace aig::gpu::detail {

struct BalanceSelectionStats {
  std::uint32_t winners = 0;
  std::uint32_t oversized = 0;
};

namespace {

constexpr std::uint32_t kBalanceLeaves = rwr::kMaxSubgraphNodes + 1;

struct BalanceGraph {
  AigView graph;
  AnalysisView analysis;
  std::uint32_t* blocked;
  NodeId* hash;
  std::size_t hash_mask;

  __device__ bool inlined(NodeId id) const {
    return id >= graph.first_and && analysis.fanout[id] == 1 && !blocked[id];
  }

  __device__ std::size_t slot(Lit a, Lit b) const {
    auto key = (static_cast<unsigned long long>(a) << 32) | b;
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    return key & hash_mask;
  }

  __device__ NodeId find(Lit x, Lit y) const {
    const Lit a = min(x, y), b = max(x, y);
    for (auto at = slot(a, b); const auto id = hash[at]; at = (at + 1) & hash_mask) {
      if (graph.fanin0[id] == a && graph.fanin1[id] == b) return id;
    }
    return 0;
  }
};

__global__ void prepare_balance_graph(BalanceGraph input) {
  const auto i = thread_index();
  const auto g = input.graph;
  const auto block_sole_use = [&](Lit lit) {
    const auto id = lit >> 1;
    // A sole use is written by either its AND or its PO, never both.
    if (id >= g.first_and && input.analysis.fanout[id] == 1) input.blocked[id] = 1;
  };
  if (i < g.node_count - g.first_and) {
    const auto id = i + g.first_and;
    const Lit a = g.fanin0[id], b = g.fanin1[id];
    if (a & 1u) block_sole_use(a);
    if (b & 1u) block_sole_use(b);
    for (auto at = input.slot(a, b);; at = (at + 1) & input.hash_mask)
      if (atomicCAS(&input.hash[at], 0u, id) == 0u) break;
  }
  if (i < g.po_count) block_sole_use(g.pos[i]);
}

struct BalanceTerm {
  Lit lit;
  std::uint32_t level;
};

struct BalancePlan {
  BalanceTerm result;
  std::uint32_t and_count;
};

__device__ BalancePlan plan_balance(BalanceGraph input, NodeId root, const Lit* leaves,
                                    std::uint32_t count, bool prefer_sharing, Lit* pairs) {
  BalanceTerm terms[kBalanceLeaves];
  for (std::uint32_t i = 0; i < count; ++i) {
    terms[i] = {leaves[i], input.analysis.level[leaves[i] >> 1]};
  }
  const auto earliest = [&](std::uint32_t n) {
    std::uint32_t best = 0;
    for (std::uint32_t i = 1; i < n; ++i) {
      if (terms[i].level < terms[best].level ||
          (terms[i].level == terms[best].level && terms[i].lit < terms[best].lit)) {
        best = i;
      }
    }
    return best;
  };
  std::uint32_t and_count = 0;
  while (count > 1) {
    const auto first = earliest(count);
    const auto a = terms[first];
    terms[first] = terms[--count];
    auto partner = earliest(count);
    const auto partner_level = terms[partner].level;
    NodeId reused = 0;
    if ((a.lit >> 1) < input.graph.node_count) {
      for (std::uint32_t i = 0; i < count; ++i) {
        if ((terms[i].lit >> 1) >= input.graph.node_count ||
            (!prefer_sharing && terms[i].level != partner_level)) continue;
        const auto hit = input.find(a.lit, terms[i].lit);
        if (hit && hit < root && !input.inlined(hit)) {
          reused = hit;
          partner = i;
          break;
        }
      }
    }
    const auto b = terms[partner];
    BalanceTerm combined;
    if (reused) {
      combined = {reused << 1, input.analysis.level[reused]};
    } else {
      pairs[2 * and_count] = a.lit;
      pairs[2 * and_count + 1] = b.lit;
      combined = {(input.graph.node_count + and_count) << 1, 1 + max(a.level, b.level)};
      ++and_count;
    }
    terms[partner] = terms[--count];
    bool duplicate = false;
    if (reused) {
      for (std::uint32_t i = 0; i < count; ++i) {
        if (terms[i].lit == (combined.lit ^ 1u)) return {{0, 0}, 0};
        duplicate |= terms[i].lit == combined.lit;
      }
    }
    if (!duplicate) terms[count++] = combined;
  }
  return {count ? terms[0] : BalanceTerm{1, 0}, and_count};
}

__device__ bool same_tree(BalanceGraph input, NodeId root, BalancePlan plan,
                           const Lit* pairs, Lit* mapped) {
  const auto resolve = [&](Lit lit) {
    const auto id = lit >> 1;
    if (id < input.graph.node_count) return lit;
    return mapped[id - input.graph.node_count] ^ (lit & 1u);
  };
  for (std::uint32_t i = 0; i < plan.and_count; ++i) {
    const auto id = input.find(resolve(pairs[2 * i]), resolve(pairs[2 * i + 1]));
    if (!id) return false;
    mapped[i] = id << 1;
  }
  return resolve(plan.result.lit) == (root << 1);
}

// Records past `capacity` are not stored: their roots go to `overflow` instead, for a second
// launch over the listed roots once the records have room for them.
__global__ void find_balance_candidates(BalanceGraph input, bool prefer_sharing, bool require_improvement,
                                         std::uint32_t* counts, std::uint32_t* winner_by_root,
                                         ReplacementRecord* records, std::uint32_t capacity,
                                         NodeId* overflow, const NodeId* list, std::uint32_t listed) {
  const auto i = thread_index();
  const auto g = input.graph;
  if (i >= (list ? listed : g.node_count - g.first_and)) return;
  const auto root = list ? list[i] : g.first_and + i;
  if (input.inlined(root) ||
      (!input.inlined(g.fanin0[root] >> 1) && !input.inlined(g.fanin1[root] >> 1))) return;

  Lit leaves[kBalanceLeaves];
  std::uint32_t count = 0;
  std::uint32_t pending = kBalanceLeaves;
  leaves[--pending] = root << 1;
  while (pending < kBalanceLeaves) {
    const auto lit = leaves[pending++];
    const auto id = lit >> 1;
    if (id == root || input.inlined(id)) {
      if (count + 2 > pending) {
        atomicAdd(counts + 1, 1u);
        return;
      }
      leaves[--pending] = g.fanin1[id];
      leaves[--pending] = g.fanin0[id];
    } else {
      leaves[count++] = lit;
    }
  }
  const auto owned = count - 1;
  std::uint32_t unique = 0;
  bool contradiction = false;
  for (std::uint32_t i = 0; i < count; ++i) {
    const auto lit = leaves[i];
    if (lit == 1) continue;
    contradiction |= lit == 0;
    bool duplicate = false;
    for (std::uint32_t j = 0; j < unique; ++j) {
      contradiction |= leaves[j] == (lit ^ 1u);
      duplicate |= leaves[j] == lit;
    }
    if (contradiction) break;
    if (!duplicate) leaves[unique++] = lit;
  }

  const auto old_level = input.analysis.level[root];
  Lit pairs[2 * rwr::kMaxSubgraphNodes];
  auto plan = contradiction ? BalancePlan{{0, 0}, 0}
                            : plan_balance(input, root, leaves, unique, prefer_sharing, pairs);
  if (prefer_sharing && plan.result.level > old_level)
    plan = plan_balance(input, root, leaves, unique, false, pairs);
  if (plan.result.level > old_level) return;
  if (plan.result.level == old_level && plan.and_count == owned &&
      (require_improvement || same_tree(input, root, plan, pairs, leaves))) return;

  // Every recorded tree owns at least two ANDs and the trees partition the graph.
  const auto index = atomicAdd(counts, 1u);
  if (index >= capacity) {
    overflow[index - capacity] = root;
    return;
  }
  auto& record = records[index];
  record.match = {root, static_cast<std::int32_t>(owned - plan.and_count), plan.result.level, 0, 0};
  record.output = plan.result.lit;
  record.and_count = plan.and_count;
  for (std::uint32_t j = 0; j < 2 * plan.and_count; ++j) record.ands[j] = pairs[j];
  winner_by_root[root] = index + 1;
}

}  // namespace

// The graph uses canonical fanin ordering and analysis from the same snapshot.
// The quadratic work is bounded by one replacement record. Larger trees are
// reported to the caller for an ordered device rebuild.
inline Status prepare_balance_candidates(AigView graph, AnalysisView analysis, bool prefer_sharing,
                                         WordBuffer& scratch, SelectedView& selected,
                                         BalanceSelectionStats& stats,
                                         bool require_improvement = false,
                                         std::uint64_t* density = nullptr) {
  selected = {};
  stats = {};
  if (!graph.first_and || graph.first_and > graph.node_count ||
      graph.node_count != analysis.node_count || !analysis.fanout || !analysis.level)
    return std::unexpected("GPU balance requires analysis of the current graph");
  const auto ands = graph.node_count - graph.first_and;
  if (ands && graph.node_count > (kMaxNodeId >> 1))
    return std::unexpected("GPU balance old node IDs exceed the replacement reference limit");
  const auto slots = std::bit_ceil(2 * std::size_t{ands} + 1);
  const auto fixed_words = 2 + 2 * std::size_t{graph.node_count} + slots;
  constexpr auto record_words = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
  // Every recorded tree owns at least two ANDs, so at most ands / 2 roots record one. The
  // records start at a guess, from the density of the last pass when there was one, and the
  // roots past it are listed after them.
  const std::uint32_t most = ands / 2;
  const auto guess = density && *density ? ((std::uint64_t{ands} * *density) >> 20) * 5 / 4 + 1024
                                         : std::uint64_t{most} / 16;
  const auto capacity = static_cast<std::uint32_t>(std::min<std::uint64_t>(guess, most));
  if (auto status = scratch.reserve(fixed_words + record_words * capacity + (most - capacity));
      !status) return status;
  auto* counts = scratch.data();
  auto* blocked = counts + 2;
  auto* winners = blocked + graph.node_count;
  auto* hash = winners + graph.node_count;
  auto* records = reinterpret_cast<ReplacementRecord*>(hash + slots);
  auto* overflow = hash + slots + record_words * capacity;
  selected = {counts, counts, records, winners};
  if (auto status = check(cudaMemsetAsync(counts, 0, fixed_words * sizeof(*counts)),
                          "initialize GPU balance selection"); !status) return status;
  if (!ands) return {};

  const BalanceGraph input{graph, analysis, blocked, hash, slots - 1};
  prepare_balance_graph<<<blocks(std::max(ands, graph.po_count)), kBlockSize>>>(input);
  if (auto status = check(cudaGetLastError(), "prepare GPU balance graph"); !status) return status;
  find_balance_candidates<<<blocks(ands), kBlockSize>>>(input, prefer_sharing, require_improvement,
                                                             counts, winners, records, capacity,
                                                             overflow, nullptr, 0);
  if (auto status = check(cudaGetLastError(), "find GPU balance candidates"); !status) return status;
  static_assert(sizeof(BalanceSelectionStats) == 2 * sizeof(*counts));
  if (auto status = copy_and_wait(&stats, counts, sizeof(stats), cudaMemcpyDeviceToHost, nullptr);
      !status) return status;
  if (density) *density = (std::uint64_t{stats.winners} << 20) / ands + 1;
  if (stats.winners <= capacity) return {};
  // Grow the records to the exact count, keeping everything before them, and find the
  // listed trees again. The search is deterministic, so they are the trees it listed.
  WordBuffer grown;
  const auto kept = fixed_words + record_words * capacity;
  if (auto status = grown.reserve(fixed_words + record_words * stats.winners); !status)
    return status;
  if (auto status = check(cudaMemcpyAsync(grown.data(), scratch.data(), kept * sizeof(std::uint32_t),
                                          cudaMemcpyDeviceToDevice),
                          "copy GPU balance selection");
      !status) return status;
  counts = grown.data();
  blocked = counts + 2;
  winners = blocked + graph.node_count;
  hash = winners + graph.node_count;
  records = reinterpret_cast<ReplacementRecord*>(hash + slots);
  const std::uint32_t listed = stats.winners - capacity;
  if (auto status = check(cudaMemcpyAsync(counts, &capacity, sizeof(capacity), cudaMemcpyHostToDevice),
                          "reset GPU balance count");
      !status) return status;
  const BalanceGraph again{graph, analysis, blocked, hash, slots - 1};
  find_balance_candidates<<<blocks(listed), kBlockSize>>>(again, prefer_sharing, require_improvement,
                                                          counts, winners, records, stats.winners,
                                                          nullptr, overflow, listed);
  if (auto status = check(cudaGetLastError(), "find listed GPU balance candidates"); !status)
    return status;
  BalanceSelectionStats found{};
  if (auto status = copy_and_wait(&found, counts, sizeof(found), cudaMemcpyDeviceToHost, nullptr);
      !status) return status;
  if (found.winners != stats.winners)
    return std::unexpected("GPU balance found different trees again");
  // The old buffer is freed once the device is done with the list in it.
  scratch.swap(grown);
  selected = {counts, counts, records, winners};
  return {};
}

}  // namespace aig::gpu::detail
