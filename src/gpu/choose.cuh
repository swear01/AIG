#pragma once

#include "gpu/evaluate.hpp"
#include "internal.cuh"
#include "selection.cuh"

namespace aig::gpu::detail {

template <unsigned OwnCapacity, unsigned ProtCapacity>
struct SelectionCandidate {
  static constexpr bool kDeferRecords = false;
  ReplacementRecord replacement;
  std::uint32_t own_count, prot_count;
  NodeId own[OwnCapacity];
  NodeId prot[ProtCapacity];
};

using Rank = unsigned long long;
constexpr unsigned kOwn = 1, kOwnNonRoot = 2, kProt = 4;

struct Claims {
  Rank* own;
  Rank* own_nonroot;
  Rank* prot;
  unsigned* taken;
  unsigned* closed;
};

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
  return gain | m.root;
}

template <class Candidate>
__global__ void claim(const Candidate* candidates, const std::uint32_t* count, Claims claims) {
  const auto i = thread_index();
  if (i >= *count || claims.closed[i]) return;
  const auto& c = candidates[i];
  if (c.replacement.match.gain < 0) return;
  const auto root = c.replacement.match.root;
  for (unsigned k = 0; k < c.own_count; ++k) {
    const auto v = c.own[k];
    if (claims.taken[v] & (v == root ? kOwn : kOwn | kProt)) {
      claims.closed[i] = 1;
      return;
    }
  }
  for (unsigned k = 0; k < c.prot_count; ++k) {
    if (claims.taken[c.prot[k]] & kOwnNonRoot) {
      claims.closed[i] = 1;
      return;
    }
  }
  const auto rank = priority(c);
  for (unsigned k = 0; k < c.own_count; ++k) {
    const auto v = c.own[k];
    atomicMin(claims.own + v, rank);
    if (v != root) atomicMin(claims.own_nonroot + v, rank);
  }
  for (unsigned k = 0; k < c.prot_count; ++k) atomicMin(claims.prot + c.prot[k], rank);
}

template <class Candidate>
__global__ void select_winners(const Candidate* candidates, const std::uint32_t* count,
                               Claims claims, std::uint32_t* selected, std::uint32_t* winner_slot,
                               std::uint32_t* winner_by_root) {
  const auto i = thread_index();
  if (i >= *count || claims.closed[i]) return;
  const auto& c = candidates[i];
  if (c.replacement.match.gain < 0) return;
  const auto root = c.replacement.match.root;
  const auto rank = priority(c);
  for (unsigned k = 0; k < c.own_count; ++k) {
    const auto v = c.own[k];
    if (claims.own[v] < rank || (v != root && claims.prot[v] < rank)) return;
  }
  for (unsigned k = 0; k < c.prot_count; ++k) {
    if (claims.own_nonroot[c.prot[k]] < rank) return;
  }
  claims.closed[i] = 1;
  for (unsigned k = 0; k < c.own_count; ++k) {
    const auto v = c.own[k];
    atomicOr(claims.taken + v, v == root ? kOwn : kOwn | kOwnNonRoot);
  }
  for (unsigned k = 0; k < c.prot_count; ++k) atomicOr(claims.taken + c.prot[k], kProt);
  const auto index = atomicAdd(selected, 1u);
  winner_slot[index] = i;
  if (winner_by_root) winner_by_root[root] = index + 1;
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
                         SelectedView& view, cudaStream_t stream, bool release_growth = false) {
  const auto reserve_table = [&](WordBuffer& buffer, std::size_t words) {
    return release_growth ? buffer.reserve_released(words) : buffer.reserve(words);
  };
  const auto rank_bytes = 3 * nodes * sizeof(Rank);
  const auto rank_words = rank_bytes / sizeof(std::uint32_t);
  if (auto status = reserve_table(claims_buffer, rank_words + nodes + size); !status) return status;
  auto* ranks = reinterpret_cast<Rank*>(claims_buffer.data());
  auto* taken = claims_buffer.data() + rank_words;
  const Claims claims{ranks, ranks + nodes, ranks + 2 * nodes, taken, taken + nodes};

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
  if (auto status = check(cudaMemsetAsync(taken, 0,
          (nodes + size) * sizeof(*taken), stream), "initialize GPU selection state");
      !status) return status;

  // Later waves reconsider candidates that only lost to rejected claims.
  for (unsigned wave = 0; wave < kSelectionWaves; ++wave) {
    if (auto status = check(cudaMemsetAsync(ranks, 0xff,
            rank_bytes, stream), "reset GPU claims"); !status) return status;
    claim<<<blocks(size), kBlockSize, 0, stream>>>(result, count, claims);
    if (auto status = check(cudaGetLastError(), "claim"); !status) return status;
    select_winners<<<blocks(size), kBlockSize, 0, stream>>>(result, count, claims, selected,
                                                           winner_slot, winner_by_root);
    if (auto status = check(cudaGetLastError(), "select_winners"); !status) return status;
  }
  if constexpr (Candidate::kDeferRecords) {
    view = {count, selected, nullptr, winner_by_root};
    return {};
  }
  std::uint32_t winners = 0;
  if (auto status = copy_and_wait(&winners, selected, sizeof(winners), cudaMemcpyDeviceToHost, stream);
      !status) return status;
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
  view = {count, selected, winners == 0 ? nullptr : records, winner_by_root};
  return {};
}

}  // namespace aig::gpu::detail
