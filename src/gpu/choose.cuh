#pragma once

#include <algorithm>

#include <cooperative_groups.h>

#include "gpu/evaluate.hpp"
#include "internal.cuh"
#include "selection.cuh"

namespace aig::gpu::detail {

// With ExclusiveRoots, a nonzero match.slot marks a candidate whose root, like the rest of
// its own nodes, may not be protected by another winner.
template <unsigned OwnCapacity, unsigned ProtCapacity, bool ExclusiveRoots = false>
struct SelectionCandidate {
  static constexpr bool kDeferRecords = false;
  static constexpr bool kExclusiveRoots = ExclusiveRoots;
  ReplacementRecord replacement;
  std::uint32_t own_count, prot_count;
  NodeId own[OwnCapacity];
  NodeId prot[ProtCapacity];
};

using Rank = unsigned long long;

// Three priorities per node, then taken, closed and two wave counters.
constexpr std::size_t rank_words(std::size_t nodes) {
  return 3 * nodes * sizeof(Rank) / sizeof(std::uint32_t);
}

constexpr std::size_t claim_words(std::size_t nodes, std::size_t candidates) {
  return rank_words(nodes) + nodes + candidates + 2;
}

// The root other winners may still protect, or kNoSharedRoot.
constexpr NodeId kNoSharedRoot = ~NodeId{0};
template <class Candidate>
__device__ inline NodeId shared_root(const Candidate& c) {
  if constexpr (requires { Candidate::kExclusiveRoots; }) {
    if (Candidate::kExclusiveRoots && c.replacement.match.slot != 0) return kNoSharedRoot;
  }
  return c.replacement.match.root;
}
constexpr unsigned kOwn = 1, kOwnNonRoot = 2, kProt = 4;

// Waves over every candidate before the still-open ones are listed.
constexpr unsigned kFullWaves = 3;

struct Claims {
  Rank* own;
  Rank* own_nonroot;
  Rank* prot;
  unsigned* taken;
  unsigned* closed;
};

// The candidates one wave visits: all of them, or the open ones listed backwards from `end`.
struct Wave {
  const std::uint32_t* count;
  const std::uint32_t* end;
};

__device__ inline bool wave_item(Wave wave, std::uint32_t k, std::uint32_t& i) {
  if (k >= *wave.count) return false;
  i = wave.end ? *(wave.end - 1 - k) : k;
  return true;
}

__device__ inline bool wave_candidate(Wave wave, std::uint32_t& i) {
  return wave_item(wave, thread_index(), i);
}

// Calls f on every protected node: the prot list, then for an exclusive candidate the
// match.sub nodes after its own nodes. Stops at the first node where f returns true.
template <class Candidate, class F>
__device__ inline bool any_protected(const Candidate& c, F&& f) {
  for (unsigned k = 0; k < c.prot_count; ++k)
    if (f(c.prot[k])) return true;
  if constexpr (requires { Candidate::kExclusiveRoots; }) {
    if (Candidate::kExclusiveRoots) {
      for (unsigned k = 0; k < c.replacement.match.sub; ++k)
        if (f(c.own[c.own_count + k])) return true;
    }
  }
  return false;
}

template <class Candidate>
__device__ inline Rank priority(const Candidate& candidate) {
  const auto m = candidate.replacement.match;
  // Reverse the signed gain order for atomicMin.
  const auto gain = Rank{static_cast<std::uint32_t>(m.gain) ^ 0x7fffffffu} << 32;
  if constexpr (requires { Candidate::kTimingPriority; }) {
    if (Candidate::kTimingPriority && m.gain == 0) {
      if (!m.slot) return gain | 0x80000000u | m.root;
      // Spread overlapping timing edits across a wave instead of walking ID order.
      const auto order = (m.root ^ (m.root >> 16)) * 0x9e3779b9u;
      return gain | (order & 0x7fffffffu);
    }
  }
  if constexpr (requires { Candidate::kExclusiveRoots; }) {
    // An exact replacement wins ties over one that claims a whole fanout window.
    if (Candidate::kExclusiveRoots && m.slot) return gain | 0x80000000u | m.root;
  }
  return gain | m.root;
}

template <class Candidate>
__device__ void claim_one(const Candidate* candidates, std::uint32_t i, Claims claims) {
  if (claims.closed[i]) return;
  const auto& c = candidates[i];
  if (c.replacement.match.gain < 0) return;
  const auto root = shared_root(c);
  for (unsigned k = 0; k < c.own_count; ++k) {
    const auto v = c.own[k];
    if (claims.taken[v] & (v == root ? kOwn : kOwn | kProt)) {
      claims.closed[i] = 1;
      return;
    }
  }
  if (any_protected(c, [&](NodeId v) { return (claims.taken[v] & kOwnNonRoot) != 0; })) {
    claims.closed[i] = 1;
    return;
  }
  const auto rank = priority(c);
  for (unsigned k = 0; k < c.own_count; ++k) {
    const auto v = c.own[k];
    atomicMin(claims.own + v, rank);
    if (v != root) atomicMin(claims.own_nonroot + v, rank);
  }
  any_protected(c, [&](NodeId v) {
    atomicMin(claims.prot + v, rank);
    return false;
  });
}

template <class Candidate>
__global__ void claim(const Candidate* candidates, Wave wave, Claims claims) {
  std::uint32_t i;
  if (wave_candidate(wave, i)) claim_one(candidates, i, claims);
}

template <class Candidate>
__device__ void select_one(const Candidate* candidates, std::uint32_t i, Claims claims,
                           std::uint32_t* selected, std::uint32_t* winner_slot,
                           std::uint32_t* winner_by_root, std::uint32_t number,
                           std::uint32_t* last_winning) {
  if (claims.closed[i]) return;
  const auto& c = candidates[i];
  if (c.replacement.match.gain < 0) return;
  const auto root = shared_root(c);
  const auto rank = priority(c);
  for (unsigned k = 0; k < c.own_count; ++k) {
    const auto v = c.own[k];
    if (claims.own[v] < rank || (v != root && claims.prot[v] < rank)) return;
  }
  if (any_protected(c, [&](NodeId v) { return claims.own_nonroot[v] < rank; })) return;
  claims.closed[i] = 1;
  for (unsigned k = 0; k < c.own_count; ++k) {
    const auto v = c.own[k];
    atomicOr(claims.taken + v, v == root ? kOwn : kOwn | kOwnNonRoot);
  }
  any_protected(c, [&](NodeId v) {
    atomicOr(claims.taken + v, kProt);
    return false;
  });
  *last_winning = number;
  const auto index = atomicAdd(selected, 1u);
  winner_slot[index] = i;
  if (winner_by_root) winner_by_root[c.replacement.match.root] = index + 1;
}

template <class Candidate>
__global__ void select_winners(const Candidate* candidates, Wave wave, Claims claims,
                               std::uint32_t* selected, std::uint32_t* winner_slot,
                               std::uint32_t* winner_by_root, std::uint32_t number,
                               std::uint32_t* last_winning) {
  std::uint32_t i;
  if (wave_candidate(wave, i))
    select_one(candidates, i, claims, selected, winner_slot, winner_by_root, number, last_winning);
}

// Lists the candidates that neither won nor were blocked. Their order does not matter.
template <class Candidate>
__global__ void list_open(const Candidate* candidates, const std::uint32_t* count,
                          const unsigned* closed, std::uint32_t* open, std::uint32_t* end) {
  const auto i = thread_index();
  if (i >= *count || closed[i] || candidates[i].replacement.match.gain < 0) return;
  *(end - 1 - atomicAdd(open, 1u)) = i;
}

// A listed wave reads ranks only at the nodes of its own open candidates, so it resets
// those instead of the whole table.
template <class Candidate>
__device__ void reset_one(const Candidate* candidates, std::uint32_t i, Claims claims) {
  if (claims.closed[i]) return;
  const auto& c = candidates[i];
  const auto reset = [&](NodeId v) {
    claims.own[v] = claims.own_nonroot[v] = claims.prot[v] = ~Rank{0};
  };
  for (unsigned k = 0; k < c.own_count; ++k) reset(c.own[k]);
  any_protected(c, [&](NodeId v) {
    reset(v);
    return false;
  });
}

template <class Candidate>
__global__ void reset_claims(const Candidate* candidates, Wave wave, Claims claims) {
  std::uint32_t i;
  if (wave_candidate(wave, i)) reset_one(candidates, i, claims);
}

// The waves after the first ones, in one launch whose blocks are all resident: each wave
// resets, claims and selects with a grid-wide barrier between the steps. The open list
// replaces the full candidate range when it fits beside the winners. A wave that selects
// nothing changes nothing in the next one, so the loop stops there; every other wave
// closes at least one open candidate, so there are at most as many waves as candidates.
template <class Candidate>
__global__ void select_fixpoint(const Candidate* candidates, const std::uint32_t* count,
                                std::uint32_t size, const std::uint32_t* open_count,
                                std::uint32_t* winner_slot, Claims claims,
                                std::uint32_t* selected, std::uint32_t* winner_by_root,
                                std::uint32_t first_number, std::uint32_t* last_winning,
                                bool after_full) {
  // After the full waves only the open candidates are left; without them, all are.
  // Every block reads the same counts here, so all of them take the same path.
  const auto open = after_full ? *open_count : *count;
  if (!open) return;
  const bool listed = after_full && std::uint64_t{*selected} + 2 * std::uint64_t{open} <= size;
  const Wave wave = listed ? Wave{open_count, winner_slot + size} : Wave{count, nullptr};
  const auto items = listed ? open : *count;
  // Items that fit one block are left to the first block, which needs no grid barrier.
  const bool single = gridDim.x == 1 || items <= blockDim.x;
  if (single && blockIdx.x != 0) return;
  const auto barrier = [single] {
    if (single) __syncthreads();
    else cooperative_groups::this_grid().sync();
  };
  const auto first = single ? threadIdx.x : thread_index();
  const auto stride = single ? blockDim.x : gridDim.x * blockDim.x;
  for (std::uint32_t number = first_number;; ++number) {
    std::uint32_t i;
    for (auto k = first; k < items; k += stride)
      if (wave_item(wave, k, i)) reset_one(candidates, i, claims);
    barrier();
    for (auto k = first; k < items; k += stride)
      if (wave_item(wave, k, i)) claim_one(candidates, i, claims);
    barrier();
    for (auto k = first; k < items; k += stride)
      if (wave_item(wave, k, i))
        select_one(candidates, i, claims, selected, winner_slot, winner_by_root, number,
                   last_winning);
    barrier();
    // No thread writes last_winning again before two more barriers.
    if (*last_winning != number) return;
  }
}

// Clears the selection marks at the nodes the candidates name, in place of clearing the
// whole table.
template <class Candidate>
__global__ void reset_taken(const Candidate* candidates, const std::uint32_t* count,
                            std::uint32_t size, Claims claims) {
  const auto end = min(*count, size);
  for (auto i = thread_index(); i < end; i += gridDim.x * blockDim.x) {
    const auto& c = candidates[i];
    if (c.replacement.match.gain < 0) continue;
    for (unsigned k = 0; k < c.own_count; ++k) claims.taken[c.own[k]] = 0;
    any_protected(c, [&](NodeId v) {
      claims.taken[v] = 0;
      return false;
    });
  }
}

template <class Candidate>
__global__ void gather_winners(const Candidate* candidates, const std::uint32_t* winner_slot,
                               const std::uint32_t* winners, ReplacementRecord* records) {
  const auto count = *winners;
  for (auto i = thread_index(); i < count; i += gridDim.x * blockDim.x) {
    // Candidates only write the first and_count AND pairs; copying the rest would read
    // uninitialized memory. Zero the tail so winner records are fully defined.
    const auto& from = candidates[winner_slot[i]].replacement;
    auto& to = records[i];
    to.match = from.match;
    to.output = from.output;
    const auto and_count = from.and_count;
    to.and_count = and_count;
    constexpr auto kPairs = std::extent_v<decltype(ReplacementRecord::ands)>;
    const auto limit = 2 * and_count;
    for (unsigned k = 0; k < limit; ++k) to.ands[k] = from.ands[k];
    for (unsigned k = limit; k < kPairs; ++k) to.ands[k] = Lit{0};
  }
}

// The most blocks of select_fixpoint that are resident at once on this device.
template <class Candidate>
Status fixpoint_blocks(std::uint32_t& blocks_out) {
  static std::uint32_t cached = 0;
  if (!cached) {
    int device = 0, processors = 0, per_processor = 0;
    if (auto status = check(cudaGetDevice(&device), "cudaGetDevice"); !status) return status;
    if (auto status = check(cudaDeviceGetAttribute(&processors,
                                                   cudaDevAttrMultiProcessorCount, device),
                            "cudaDeviceGetAttribute"); !status) return status;
    if (auto status = check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                                &per_processor, select_fixpoint<Candidate>, kBlockSize, 0),
                            "cudaOccupancyMaxActiveBlocksPerMultiprocessor"); !status)
      return status;
    cached = static_cast<std::uint32_t>(std::max(1, per_processor) * processors);
  }
  blocks_out = cached;
  return {};
}

template <class Candidate, class Reserve>
Status gather_selected(const Candidate* result, const std::uint32_t* selected,
                       std::uint32_t winners, std::size_t root_words, std::size_t record_words,
                       std::uint32_t waves, WordBuffer& claims_buffer,
                       WordBuffer& records_buffer, Reserve& reserve_table, bool resident,
                       const std::uint32_t* count, SelectedView& view, cudaStream_t stream);

// With `on_device` nothing is read back: the records hold `size` winners after the winner
// slots, and the view counts them on the device. Nothing is allocated when the buffers
// already hold that layout.
template <class Candidate>
Status choose_candidates(std::uint32_t nodes, std::uint32_t size, const Candidate* result,
                         const std::uint32_t* count, std::uint32_t* selected,
                         WordBuffer& claims_buffer, WordBuffer& records_buffer, bool resident,
                         SelectedView& view, cudaStream_t stream, bool release_growth = false,
                         bool sparse = false, bool on_device = false) {
  const auto reserve_table = [&](WordBuffer& buffer, std::size_t words) {
    return release_growth ? buffer.reserve_released(words) : buffer.reserve(words);
  };
  const auto rank_bytes = rank_words(nodes) * sizeof(std::uint32_t);
  if (auto status = reserve_table(claims_buffer, claim_words(nodes, size)); !status)
    return status;
  auto* ranks = reinterpret_cast<Rank*>(claims_buffer.data());
  auto* taken = claims_buffer.data() + rank_words(nodes);
  const Claims claims{ranks, ranks + nodes, ranks + 2 * nodes, taken, taken + nodes};
  auto* open_count = taken + nodes + size;
  auto* last_winning = open_count + 1;

  const auto record_words = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
  const auto root_words = resident ? nodes : 0;
  // Slots are candidate indices. The full replacement is gathered after the winner count is
  // known, or into room for every candidate when nothing is read back.
  if (auto status = reserve_table(records_buffer,
                                  root_words + size + (on_device ? size * record_words : 0));
      !status) return status;
  auto* winner_by_root = resident ? records_buffer.data() : nullptr;
  auto* winner_slot = records_buffer.data() + root_words;
  if (resident) {
    if (auto status = check(cudaMemsetAsync(winner_by_root, 0,
            nodes * sizeof(*winner_by_root), stream), "initialize GPU winner indices");
        !status) return status;
  }
  // A sparse selection has few candidates in a large graph. It initializes the per-node
  // tables only at the nodes those candidates name.
  if (auto status = check(cudaMemsetAsync(sparse ? taken + nodes : taken, 0,
          ((sparse ? 0 : nodes) + size + 2) * sizeof(*taken), stream),
          "initialize GPU selection state");
      !status) return status;
  std::uint32_t resident_blocks = 0;
  if (auto status = fixpoint_blocks<Candidate>(resident_blocks); !status) return status;
  // Kernels that read the count on the device cover the room for every candidate.
  const auto device_grid = std::max(1u, std::min(blocks(size), resident_blocks));
  if (sparse) {
    reset_taken<<<on_device ? device_grid : blocks(size), kBlockSize, 0, stream>>>(
        result, count, size, claims);
    if (auto status = check(cudaGetLastError(), "reset_taken"); !status) return status;
  }

  std::uint32_t waves = 0;
  const auto run_wave = [&](Wave wave, std::uint32_t threads) -> Status {
    if (wave.end || sparse) {
      reset_claims<<<blocks(threads), kBlockSize, 0, stream>>>(result, wave, claims);
      if (auto status = check(cudaGetLastError(), "reset_claims"); !status) return status;
    } else if (auto status = check(cudaMemsetAsync(ranks, 0xff, rank_bytes, stream),
                                   "reset GPU claims"); !status) {
      return status;
    }
    claim<<<blocks(threads), kBlockSize, 0, stream>>>(result, wave, claims);
    if (auto status = check(cudaGetLastError(), "claim"); !status) return status;
    select_winners<<<blocks(threads), kBlockSize, 0, stream>>>(
        result, wave, claims, selected, winner_slot, winner_by_root, ++waves, last_winning);
    return check(cudaGetLastError(), "select_winners");
  };
  // A candidate that only lost to a rejected claim stays open for the next wave, so a
  // chain of candidates that block each other in turn resolves two links per wave. A
  // selection that reads nothing back has few candidates and goes straight to the waves
  // in one launch.
  bool after_full = !on_device;
  if (after_full) {
    while (waves < kFullWaves) {
      if (auto status = run_wave({count, nullptr}, size); !status) return status;
    }
    list_open<<<blocks(size), kBlockSize, 0, stream>>>(result, count, claims.closed,
                                                      open_count, winner_slot + size);
    if (auto status = check(cudaGetLastError(), "list_open"); !status) return status;
  }
  // The rest of the waves run to the fixpoint inside one launch.
  {
    const auto grid = device_grid;
    std::uint32_t first = waves + 1;
    if (grid == 1) {
      select_fixpoint<Candidate><<<1, kBlockSize, 0, stream>>>(
          result, count, size, open_count, winner_slot, claims, selected, winner_by_root, first,
          last_winning, after_full);
      if (auto status = check(cudaGetLastError(), "select_fixpoint"); !status) return status;
    } else {
      void* args[] = {&result, &count, &size, &open_count, &winner_slot,
                      const_cast<Claims*>(&claims), &selected, &winner_by_root, &first,
                      &last_winning, &after_full};
      if (auto status = check(cudaLaunchCooperativeKernel(
                                  reinterpret_cast<const void*>(&select_fixpoint<Candidate>),
                                  dim3(grid), dim3(kBlockSize), args, 0, stream),
                              "select_fixpoint"); !status) return status;
    }
  }
  if (on_device) {
    auto* records = reinterpret_cast<ReplacementRecord*>(winner_slot + size);
    if constexpr (!Candidate::kDeferRecords) {
      gather_winners<<<device_grid, kBlockSize, 0, stream>>>(result, winner_slot, selected,
                                                             records);
      if (auto status = check(cudaGetLastError(), "gather_winners"); !status) return status;
    }
    view = {count, selected, records, winner_by_root, 0};
    return {};
  }
  std::uint32_t winners = 0, progress[2] = {};  // open candidates, last winning wave
  if (auto status = check(cudaMemcpyAsync(progress, open_count, sizeof(progress),
                                          cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync");
      !status) return status;
  if (auto status = copy_and_wait(&winners, selected, sizeof(winners), cudaMemcpyDeviceToHost,
                                  stream); !status) return status;
  // Report the waves up to the first one that added nothing.
  waves = std::max(progress[1] + 1, kFullWaves);
  if constexpr (Candidate::kDeferRecords) {
    view = {count, selected, nullptr, winner_by_root, waves};
    return {};
  } else {
    return gather_selected(result, selected, winners, root_words, record_words, waves,
                           claims_buffer, records_buffer, reserve_table, resident, count, view,
                           stream);
  }
}

template <class Candidate, class Reserve>
Status gather_selected(const Candidate* result, const std::uint32_t* selected,
                       std::uint32_t winners, std::size_t root_words, std::size_t record_words,
                       std::uint32_t waves, WordBuffer& claims_buffer,
                       WordBuffer& records_buffer, Reserve& reserve_table, bool resident,
                       const std::uint32_t* count, SelectedView& view, cudaStream_t stream) {
  const auto saved_words = root_words + winners;
  // Selection is finished with the claim ranks. That buffer is larger than the
  // winner index table and stays allocated, so park the table there instead of
  // a synchronizing cudaMalloc that would run on every small-graph pass.
  auto* saved = saved_words == 0 ? nullptr : claims_buffer.data();
  if (saved_words != 0) {
    if (auto status = copy_and_wait(saved, records_buffer.data(), saved_words * sizeof(*saved),
                                    cudaMemcpyDeviceToDevice, stream);
        !status) return status;
  }
  if (auto status = reserve_table(records_buffer, root_words + std::size_t{winners} * record_words);
      !status) return status;
  auto* winner_by_root = resident ? records_buffer.data() : nullptr;
  auto* records = reinterpret_cast<ReplacementRecord*>(records_buffer.data() + root_words);
  if (saved_words != 0) {
    if (resident) {
      if (auto status = copy_and_wait(winner_by_root, saved, root_words * sizeof(*saved),
                                      cudaMemcpyDeviceToDevice, stream);
          !status) return status;
    }
    if (winners != 0) {
      const auto* slots = saved + root_words;
      gather_winners<<<blocks(winners), kBlockSize, 0, stream>>>(result, slots, selected,
                                                                 records);
      if (auto status = check(cudaGetLastError(), "gather_winners"); !status) return status;
    }
  }
  view = {count, selected, winners == 0 ? nullptr : records, winner_by_root, waves};
  return {};
}

}  // namespace aig::gpu::detail
