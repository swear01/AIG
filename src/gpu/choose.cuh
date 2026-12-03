#pragma once

#include "gpu/evaluate.hpp"
#include "internal.cuh"
#include "selection.cuh"

namespace aig::gpu::detail {

template <unsigned OwnCapacity, unsigned ProtCapacity>
struct SelectionCandidate {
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

__device__ inline Rank priority(Match m) {
  // Reverse the signed gain order for atomicMin.
  return (Rank{static_cast<std::uint32_t>(m.gain) ^ 0x7fffffffu} << 32) | m.root;
}

template <class Candidate>
__global__ void claim(const Candidate* candidates, const std::uint32_t* count, Claims claims) {
  const auto i = thread_index();
  if (i >= *count || claims.closed[i]) return;
  const auto& c = candidates[i];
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
  const auto rank = priority(c.replacement.match);
  for (unsigned k = 0; k < c.own_count; ++k) {
    const auto v = c.own[k];
    atomicMin(claims.own + v, rank);
    if (v != root) atomicMin(claims.own_nonroot + v, rank);
  }
  for (unsigned k = 0; k < c.prot_count; ++k) atomicMin(claims.prot + c.prot[k], rank);
}

template <class Candidate>
__global__ void select_winners(const Candidate* candidates, const std::uint32_t* count,
                               Claims claims, std::uint32_t* selected, ReplacementRecord* out,
                               std::uint32_t* winner_by_root) {
  const auto i = thread_index();
  if (i >= *count || claims.closed[i]) return;
  const auto& c = candidates[i];
  const auto root = c.replacement.match.root;
  const auto rank = priority(c.replacement.match);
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
  out[index] = c.replacement;
  if (winner_by_root) winner_by_root[root] = index + 1;
}

template <class Candidate>
Status choose_candidates(std::uint32_t nodes, std::uint32_t size, const Candidate* result,
                         const std::uint32_t* count, std::uint32_t* selected,
                         WordBuffer& claims_buffer, WordBuffer& records_buffer, bool resident,
                         SelectedView& view, cudaStream_t stream) {
  const auto rank_bytes = 3 * nodes * sizeof(Rank);
  const auto rank_words = rank_bytes / sizeof(std::uint32_t);
  if (auto status = claims_buffer.reserve(rank_words + nodes + size); !status) return status;
  auto* ranks = reinterpret_cast<Rank*>(claims_buffer.data());
  auto* taken = claims_buffer.data() + rank_words;
  const Claims claims{ranks, ranks + nodes, ranks + 2 * nodes, taken, taken + nodes};

  const auto record_words = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
  const auto root_words = resident ? nodes : 0;
  if (auto status = records_buffer.reserve(root_words + std::size_t{size} * record_words); !status)
    return status;
  auto* winner_by_root = resident ? records_buffer.data() : nullptr;
  auto* records = reinterpret_cast<ReplacementRecord*>(records_buffer.data() + root_words);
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
                                                           records, winner_by_root);
    if (auto status = check(cudaGetLastError(), "select_winners"); !status) return status;
  }
  view = {count, selected, records, winner_by_root};
  return {};
}

}  // namespace aig::gpu::detail
