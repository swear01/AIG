#pragma once

#include <algorithm>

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
// Listed waves are cheap and a wave past the fixpoint changes nothing, so the host
// reads the progress back after batches that double up to this size.
constexpr unsigned kMaxWaveBatch = 16;
// A wave with an open, unblocked candidate always selects the best-ranked one, so the
// loop ends on its own. This only bounds the cost of a pathological blocking chain.
constexpr unsigned kMaxSelectionWaves = 4096;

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

__device__ inline bool wave_candidate(Wave wave, std::uint32_t& i) {
  i = thread_index();
  if (i >= *wave.count) return false;
  if (wave.end) i = *(wave.end - 1 - i);
  return true;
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
__global__ void claim(const Candidate* candidates, Wave wave, Claims claims) {
  std::uint32_t i;
  if (!wave_candidate(wave, i) || claims.closed[i]) return;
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
__global__ void select_winners(const Candidate* candidates, Wave wave, Claims claims,
                               std::uint32_t* selected, std::uint32_t* winner_slot,
                               std::uint32_t* winner_by_root, std::uint32_t number,
                               std::uint32_t* last_winning) {
  std::uint32_t i;
  if (!wave_candidate(wave, i) || claims.closed[i]) return;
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
__global__ void reset_claims(const Candidate* candidates, Wave wave, Claims claims) {
  std::uint32_t i;
  if (!wave_candidate(wave, i) || claims.closed[i]) return;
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

// Clears the selection marks at the nodes the candidates name, in place of clearing the
// whole table.
template <class Candidate>
__global__ void reset_taken(const Candidate* candidates, std::uint32_t size, Claims claims) {
  const auto i = thread_index();
  if (i >= size) return;
  const auto& c = candidates[i];
  if (c.replacement.match.gain < 0) return;
  for (unsigned k = 0; k < c.own_count; ++k) claims.taken[c.own[k]] = 0;
  any_protected(c, [&](NodeId v) {
    claims.taken[v] = 0;
    return false;
  });
}

template <class Candidate>
__global__ void gather_winners(const Candidate* candidates, const std::uint32_t* winner_slot,
                               std::uint32_t winners, ReplacementRecord* records) {
  const auto i = thread_index();
  if (i >= winners) return;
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

template <class Candidate>
Status choose_candidates(std::uint32_t nodes, std::uint32_t size, const Candidate* result,
                         const std::uint32_t* count, std::uint32_t* selected,
                         WordBuffer& claims_buffer, WordBuffer& records_buffer, bool resident,
                         SelectedView& view, cudaStream_t stream, bool release_growth = false,
                         bool sparse = false) {
  const auto reserve_table = [&](WordBuffer& buffer, std::size_t words) {
    return release_growth ? buffer.reserve_released(words) : buffer.reserve(words);
  };
  const auto rank_bytes = 3 * nodes * sizeof(Rank);
  const auto rank_words = rank_bytes / sizeof(std::uint32_t);
  if (auto status = reserve_table(claims_buffer, rank_words + nodes + size + 2); !status)
    return status;
  auto* ranks = reinterpret_cast<Rank*>(claims_buffer.data());
  auto* taken = claims_buffer.data() + rank_words;
  const Claims claims{ranks, ranks + nodes, ranks + 2 * nodes, taken, taken + nodes};
  auto* open_count = taken + nodes + size;
  auto* last_winning = open_count + 1;

  const auto record_words = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
  const auto root_words = resident ? nodes : 0;
  // Slots are candidate indices. The full replacement is gathered after the winner count is known.
  if (auto status = reserve_table(records_buffer, root_words + size); !status) return status;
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
  if (sparse) {
    reset_taken<<<blocks(size), kBlockSize, 0, stream>>>(result, size, claims);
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
  // chain of candidates that block each other in turn resolves two links per wave.
  while (waves < kFullWaves) {
    if (auto status = run_wave({count, nullptr}, size); !status) return status;
  }
  list_open<<<blocks(size), kBlockSize, 0, stream>>>(result, count, claims.closed, open_count,
                                                    winner_slot + size);
  if (auto status = check(cudaGetLastError(), "list_open"); !status) return status;
  std::uint32_t winners = 0, progress[2] = {};  // open candidates, last winning wave
  const auto read_progress = [&]() -> Status {
    if (auto status = check(cudaMemcpyAsync(progress, open_count, sizeof(progress),
            cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync"); !status) return status;
    return copy_and_wait(&winners, selected, sizeof(winners), cudaMemcpyDeviceToHost, stream);
  };
  if (auto status = read_progress(); !status) return status;
  const auto open = progress[0];
  // Winners fill winner_slot from the front and the open list sits at its back. The
  // list stays intact when every open candidate could still win without reaching it.
  const bool listed = std::uint64_t{winners} + 2 * std::uint64_t{open} <= size;
  const Wave tail = listed ? Wave{open_count, winner_slot + size} : Wave{count, nullptr};
  // The winners of a wave are the only thing that changes the next one, so a wave
  // that adds none has reached the fixpoint.
  for (unsigned batch = 1; open != 0 && waves < kMaxSelectionWaves;
       batch = std::min(2 * batch, kMaxWaveBatch)) {
    const auto first = waves + 1;
    while (waves < first + batch - 1) {
      if (auto status = run_wave(tail, listed ? open : size); !status) return status;
    }
    if (auto status = read_progress(); !status) return status;
    if (progress[1] < waves) {
      // Report the waves up to the first one that added nothing.
      waves = std::max(progress[1] + 1, kFullWaves);
      break;
    }
  }
  if constexpr (Candidate::kDeferRecords) {
    view = {count, selected, nullptr, winner_by_root, waves};
    return {};
  }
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
  winner_by_root = resident ? records_buffer.data() : nullptr;
  auto* records = reinterpret_cast<ReplacementRecord*>(records_buffer.data() + root_words);
  if (saved_words != 0) {
    if (resident) {
      if (auto status = copy_and_wait(winner_by_root, saved, root_words * sizeof(*saved),
                                      cudaMemcpyDeviceToDevice, stream);
          !status) return status;
    }
    if constexpr (!Candidate::kDeferRecords) {
      if (winners != 0) {
        const auto* slots = saved + root_words;
        gather_winners<<<blocks(winners), kBlockSize, 0, stream>>>(result, slots, winners, records);
        if (auto status = check(cudaGetLastError(), "gather_winners"); !status) return status;
      }
    }
  }
  view = {count, selected, winners == 0 ? nullptr : records, winner_by_root, waves};
  return {};
}

}  // namespace aig::gpu::detail
