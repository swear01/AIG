// Exact levels for graphs whose depth far exceeds their width.
//
// A level is the fixpoint of L(v) = 1 + max(L(a), L(b)). Every value written
// here is the length of a real path, so the arrays only rise towards that
// fixpoint and any interleaving of threads is safe. The loop stops when no
// node disagrees with its fanins, which makes the result exact. IDs need not
// be topological; a cycle is reported instead of looping.
#pragma once

#include <cuda/atomic>

#include "internal.cuh"
#include "tiles.cuh"

namespace aig::gpu::detail {

using RankWord = unsigned long long;
using RankAtomic = cuda::atomic_ref<RankWord, cuda::thread_scope_device>;

inline constexpr std::uint32_t kRankWindow = kBlockSize;
inline constexpr std::uint32_t kRankFlags = 4;  // forward, reverse, cycle, padding
inline constexpr std::uint32_t kRankRounds = 4096;  // budget rounds before the tile fallback

// Words of scratch behind an 8-byte aligned pointer.
constexpr std::size_t rank_scratch_words(std::size_t nodes, bool reverse) {
  return (reverse ? 4 : 2) * nodes + kRankFlags;
}

inline RankWord* align_words(std::uint32_t* words) {
  return reinterpret_cast<RankWord*>(words + ((reinterpret_cast<std::uintptr_t>(words) >> 2) & 1u));
}

struct RankView {
  AigView g;
  std::uint32_t* level;
  std::uint32_t* rev;  // null: forward levels only
  RankWord* fwd_link;  // parent in the high word, distance to it in the low word
  RankWord* rev_link;
  std::uint32_t* flags;
  // Optional guesses that only steer the first choice of links, such as the
  // levels of the graph this one was rebuilt from. They need not be bounds.
  const std::uint32_t* level_guess = nullptr;
  const std::uint32_t* rev_guess = nullptr;
  bool level_known = false;  // level already holds exact levels
};

// The kernels are private to each file that includes this header.
namespace {

__global__ void rank_init(RankView r) {
  const auto v = thread_index();
  if (v >= r.g.node_count) return;
  if (!r.level_known) r.level[v] = 0;
  if (r.rev) r.rev[v] = 1;
}

// Point each AND at its deeper fanin and offer itself to both fanins as their
// deepest fanout. Before any level is known the choice follows the guesses,
// or the larger ID without them; a bad choice costs rounds, never correctness.
__global__ void rank_select(RankView r, bool first, bool forward, bool reverse) {
  const auto v = thread_index();
  if (v >= r.g.node_count) return;
  if (v < r.g.first_and) {
    if (forward) r.fwd_link[v] = RankWord{v} << 32;
    return;
  }
  const NodeId a = r.g.fanin0[v] >> 1, b = r.g.fanin1[v] >> 1;
  if (a >= r.g.node_count || b >= r.g.node_count) {
    r.flags[2] = 1;
    if (forward) r.fwd_link[v] = RankWord{v} << 32;
    return;
  }
  if (forward) {
    const auto la = r.level[a], lb = r.level[b];
    if (r.level[v] != 1 + max(la, lb)) r.flags[0] = 1;
    const NodeId deeper = !first ? (la >= lb ? a : b)
        : r.level_guess ? (r.level_guess[a] >= r.level_guess[b] ? a : b) : max(a, b);
    r.fwd_link[v] = (RankWord{deeper} << 32) | 1u;
  }
  if (reverse) {
    const auto above = !first ? r.rev[v] : r.rev_guess ? r.rev_guess[v] : r.g.node_count - v - 1;
    const RankWord key = (RankWord{above + 1} << 32) | v;
    atomicMax(r.rev_link + a, key);
    atomicMax(r.rev_link + b, key);
  }
}

// Turn the winning (reverse level, fanout) keys into links in place.
__global__ void rank_reverse_links(RankView r, bool first) {
  const auto v = thread_index();
  if (v >= r.g.node_count) return;
  const auto key = r.rev_link[v];
  if (!key) {
    r.rev_link[v] = RankWord{v} << 32;
    return;
  }
  // The first keys are guesses by ID and say nothing about the levels.
  if (first || r.rev[v] != static_cast<std::uint32_t>(key >> 32)) r.flags[1] = 1;
  r.rev_link[v] = (key << 32) | 1u;
}

// Asynchronous pointer jumping. A link always names a node further along the
// same chain together with the exact distance to it.
__device__ inline std::uint32_t rank_chase(RankWord* links, std::uint32_t v, std::uint32_t limit,
                                           std::uint32_t* flags) {
  auto word = RankAtomic(links[v]).load(cuda::memory_order_relaxed);
  for (;;) {
    const auto parent = static_cast<std::uint32_t>(word >> 32);
    const auto next = RankAtomic(links[parent]).load(cuda::memory_order_relaxed);
    const auto grand = static_cast<std::uint32_t>(next >> 32);
    if (grand == parent) break;
    const auto distance = std::uint64_t{static_cast<std::uint32_t>(word)} +
                          static_cast<std::uint32_t>(next);
    // A chain that returns to its start, or is longer than the graph, is a
    // cycle. Chains that only lead into one stop once it has been reported.
    if (grand == v || distance > limit) flags[2] = 1;
    if (DeviceAtomic(flags[2]).load(cuda::memory_order_relaxed)) break;
    word = (RankWord{grand} << 32) | distance;
    RankAtomic(links[v]).store(word, cuda::memory_order_relaxed);
  }
  return static_cast<std::uint32_t>(word);
}

__global__ void rank_jump(RankView r, bool forward, bool reverse) {
  const auto v = thread_index();
  const auto n = r.g.node_count;
  if (v >= n) return;
  if (forward) {
    const auto distance = rank_chase(r.fwd_link, v, n, r.flags);
    if (distance > r.level[v]) r.level[v] = distance;
  }
  if (reverse) {
    const auto u = n - 1 - v;
    const auto distance = 1 + rank_chase(r.rev_link, u, n, r.flags);
    if (distance > r.rev[u]) r.rev[u] = distance;
  }
}

// Even threads walk one ID window forward and relax each node in place; odd
// threads walk it backward for reverse levels. This settles the short
// stretches where the choice of link depends on the exact level just below.
__global__ void rank_sweep(RankView r, std::uint32_t shift, bool forward, bool reverse) {
  const auto i = thread_index();
  const std::uint64_t base = std::uint64_t{r.g.first_and} + std::uint64_t{i >> 1} * kRankWindow;
  const std::uint64_t begin = base > shift + r.g.first_and ? base - shift : r.g.first_and;
  const std::uint64_t end = min(base + kRankWindow - shift, std::uint64_t{r.g.node_count});
  if (begin >= end) return;
  const auto lo = static_cast<NodeId>(begin), hi = static_cast<NodeId>(end);
  const auto n = r.g.node_count;
  if (!(i & 1u)) {
    if (!forward) return;
    for (NodeId v = lo; v < hi; ++v) {
      const NodeId a = r.g.fanin0[v] >> 1, b = r.g.fanin1[v] >> 1;
      if (a >= n || b >= n) return;
      const auto level = 1 + max(DeviceAtomic(r.level[a]).load(cuda::memory_order_relaxed),
                                 DeviceAtomic(r.level[b]).load(cuda::memory_order_relaxed));
      if (level > n) {
        r.flags[2] = 1;
        return;
      }
      if (level > DeviceAtomic(r.level[v]).load(cuda::memory_order_relaxed))
        DeviceAtomic(r.level[v]).store(level, cuda::memory_order_relaxed);
    }
  } else if (reverse) {
    for (NodeId v = hi; v-- > lo;) {
      const NodeId a = r.g.fanin0[v] >> 1, b = r.g.fanin1[v] >> 1;
      if (a >= n || b >= n) return;
      const auto level = DeviceAtomic(r.rev[v]).load(cuda::memory_order_relaxed) + 1;
      if (level > n + 1) {
        r.flags[2] = 1;
        return;
      }
      atomicMax(r.rev + a, level);
      atomicMax(r.rev + b, level);
    }
  }
}

}  // namespace

// Fills level (and rev when present). Sets acyclic to false when the fanins
// form a cycle or name a node outside the graph.
inline Status rank_levels(RankView r, cudaStream_t stream, std::uint32_t& rounds, bool& acyclic) {
  const auto n = r.g.node_count;
  const auto grid = blocks(n);
  const auto ands = n - r.g.first_and;
  const auto walkers = blocks(2 * (ands / kRankWindow + 2));
  bool forward = !r.level_known, reverse = r.rev != nullptr;
  acyclic = false;
  rank_init<<<grid, kBlockSize, 0, stream>>>(r);
  if (auto status = check(cudaMemsetAsync(r.flags, 0, kRankFlags * sizeof(*r.flags), stream),
                          "clear rank flags"); !status) return status;
  // Each round makes at least one more level exact, so an acyclic graph
  // settles within its depth and the bound below is never the reason to stop.
  for (rounds = 0; rounds <= n; ++rounds) {
    if (reverse) {
      if (auto status = check(cudaMemsetAsync(r.rev_link, 0, std::size_t{n} * sizeof(RankWord),
                                              stream), "clear reverse rank links"); !status)
        return status;
    }
    // The cycle flag of the previous round's jumps and sweeps is read below.
    if (auto status = check(cudaMemsetAsync(r.flags, 0, 2 * sizeof(*r.flags), stream),
                            "clear rank flags"); !status) return status;
    rank_select<<<grid, kBlockSize, 0, stream>>>(r, rounds == 0, forward, reverse);
    if (reverse) rank_reverse_links<<<grid, kBlockSize, 0, stream>>>(r, rounds == 0);
    if (auto status = check(cudaGetLastError(), "select rank links"); !status) return status;
    std::uint32_t seen[kRankFlags];
    if (auto status = copy_and_wait(seen, r.flags, sizeof(seen), cudaMemcpyDeviceToHost, stream);
        !status) return status;
    if (seen[2]) return {};
    // A settled direction stays settled: its values are exact and never fall.
    forward = forward && seen[0];
    reverse = reverse && seen[1];
    if (!forward && !reverse) {
      acyclic = true;
      return {};
    }
    rank_jump<<<grid, kBlockSize, 0, stream>>>(r, forward, reverse);
    rank_sweep<<<walkers, kBlockSize, 0, stream>>>(r, (rounds & 1u) ? kRankWindow / 2 : 0,
                                                   forward, reverse);
    if (auto status = check(cudaGetLastError(), "rank levels"); !status) return status;
  }
  return {};
}

}  // namespace aig::gpu::detail
