#include "gpu/evaluate.hpp"

#include <algorithm>
#include <cassert>
#include <type_traits>

#include "choose.cuh"
#include "hash.cuh"
#include "refactor/window.hpp"

namespace aig::gpu {
namespace {

using refactor_detail::Packed;
using refactor_detail::PackedReplacement;
using refactor_detail::View;

constexpr unsigned kLocalAndCapacity = std::extent_v<decltype(ReplacementRecord::ands)> / 2;
// Every retained local AND reaches the output, so L ANDs have at most L + 1
// old fanins. The replacement can also protect the original cut leaves.
constexpr unsigned kProtCapacity = kRefactorMaxLeaves + kLocalAndCapacity + 1;
using RefactorCandidate = detail::SelectionCandidate<std::extent_v<decltype(Packed::own)>,
                                                     std::extent_v<decltype(Packed::prot)>>;
using LargeRefactorCandidate = detail::SelectionCandidate<std::extent_v<decltype(Packed::own)>,
                                                          kProtCapacity>;

template <class Evaluation, class Candidate>
__global__ void evaluate_refactor_roots(View graph, detail::HashView hash, unsigned max_leaves,
                                       std::uint32_t max_depth, bool zero_gain,
                                       unsigned first_cut_leaves, std::uint32_t capacity,
                                       std::uint32_t* count, Candidate* candidates,
                                       const std::uint8_t* active) {
  const auto index = detail::thread_index();
  if (index >= graph.num_nodes - graph.first_and) return;
  const auto root = graph.first_and + index;
  if (active && !active[root]) return;
  Evaluation packed;
  const auto lookup = [&](Lit a, Lit b) { return hash.find(a, b); };
  if (!refactor_detail::evaluate_root(graph, root, max_leaves, max_depth, zero_gain,
                                      kLocalAndCapacity, lookup, packed, first_cut_leaves)) return;
  if (packed.n_local > kLocalAndCapacity) return;
  constexpr auto prot_capacity = std::extent_v<decltype(Candidate::prot)>;
  if (packed.n_prot > prot_capacity) {
    assert(packed.n_prot <= prot_capacity);
    return;
  }

  const auto slot = atomicAdd(count, 1u);
  if (slot >= capacity) return;
  auto& candidate = candidates[slot];
  auto& replacement = candidate.replacement;
  replacement.match = {root, static_cast<std::int32_t>(packed.gain), packed.new_level, 0, 0};
  replacement.output = packed.output;
  replacement.and_count = packed.n_local;
  for (unsigned i = 0; i < packed.n_local; ++i) {
    replacement.ands[2 * i] = packed.ands[i][0];
    replacement.ands[2 * i + 1] = packed.ands[i][1];
  }
  candidate.own_count = packed.n_own;
  candidate.prot_count = packed.n_prot;
  for (unsigned i = 0; i < packed.n_own; ++i) candidate.own[i] = packed.own[i];
  for (unsigned i = 0; i < packed.n_prot; ++i) candidate.prot[i] = packed.prot[i];
}

}  // namespace

Status CandidateEvaluator::run_refactor_device(const DeviceAig& graph, const DeviceAnalysis& timing,
                                                std::uint32_t max_depth, unsigned max_leaves,
                                                bool zero_gain, cudaStream_t stream,
                                                const std::uint8_t* active) {
  selected_view_ = {};
  if (max_leaves < kRefactorMinLeaves || max_leaves > kRefactorMaxLeaves) {
    return std::unexpected("refactor cut size is outside the supported range");
  }
  const auto g = graph.view();
  const auto a = timing.view();
  if (!g.node_count || !a.node_count || timing.revision_ != graph.revision_) {
    return std::unexpected("GPU refactor requires analysis of the current graph");
  }
  const auto ands = g.node_count - g.first_and;
  if (ands && g.node_count > (kMaxNodeId >> 1)) {
    return std::unexpected("GPU refactor old node IDs exceed the replacement reference limit");
  }

  if (auto status = matches_.reserve(2); !status) return status;
  auto* count = matches_.data();
  auto* selected = count + 1;
  if (auto status = detail::check(cudaMemsetAsync(count, 0, 2 * sizeof(*count), stream),
                                  "initialize GPU refactor candidate and winner counts");
      !status) return status;
  if (!ands) {
    selected_view_ = {count, selected, nullptr, nullptr};
    return {};
  }

  detail::HashView hash;
  const bool reuse_hash = hash_revision_ == graph.revision_;
  hash_revision_ = 0;
  if (auto status = detail::prepare_hash(g, hash_, hash, stream, reuse_hash); !status)
    return status;
  hash_revision_ = graph.revision_;
  const View view{g.fanin0, g.fanin1, a.fanout, a.level, a.rev_level, g.first_and, g.node_count};
  // The smaller first cut exposes more factoring opportunities in wide, shallow graphs.
  const unsigned first_cut_leaves =
      graph.depth() <= 32 && ands >= 8192 ? 5 : kRefactorFirstCutLeaves;
  const auto collect = [&]<class Candidate, bool Sparse>() -> Status {
    static_assert(sizeof(Candidate) % sizeof(std::uint32_t) == 0);
    using Evaluation = std::conditional_t<Sparse, PackedReplacement<kLocalAndCapacity>, Packed>;
    constexpr auto candidate_words = sizeof(Candidate) / sizeof(std::uint32_t);
    const auto evaluate = [&](std::uint32_t capacity) {
      const auto words = std::size_t{capacity} * candidate_words;
      const auto status = Sparse
          ? results_.reserve_scratch(words, stream) : results_.reserve(words);
      if (!status) return status;
      auto* records = reinterpret_cast<Candidate*>(results_.data());
      evaluate_refactor_roots<Evaluation><<<detail::blocks(ands), detail::kBlockSize, 0, stream>>>(
          view, hash, max_leaves, max_depth, zero_gain, first_cut_leaves, capacity, count, records, active);
      return detail::check(cudaGetLastError(), "evaluate_refactor_roots");
    };
    std::uint32_t size = ands;
    if constexpr (Sparse) {
      // Zero-gain passes can have candidates at most roots. Positive-gain passes are sparse.
      const auto estimate = zero_gain ? 9 * std::uint64_t{ands} / 16 : ands / 128;
      const auto capacity = static_cast<std::uint32_t>(std::min<std::size_t>(
          ands, std::max<std::size_t>(estimate, results_.bytes() / sizeof(Candidate))));
      if (auto status = evaluate(capacity); !status) return status;
      if (auto status = detail::copy_and_wait(&size, count, sizeof(size), cudaMemcpyDeviceToHost,
                                             stream); !status) return status;
      if (!size) {
        selected_view_ = {count, selected, nullptr, nullptr};
        return {};
      }
      if (size > capacity) {
        if (auto status = detail::check(cudaMemsetAsync(count, 0, sizeof(*count), stream),
                                        "reset GPU refactor candidate count"); !status) return status;
        if (auto status = evaluate(size); !status) return status;
      }
    } else if (auto status = evaluate(size); !status) {
      return status;
    }
    const auto* candidates = reinterpret_cast<const Candidate*>(results_.data());
    return detail::choose_candidates(g.node_count, size, candidates, count, selected, claims_,
                                     selected_, true, selected_view_, stream);
  };
  if (ands >= detail::kSparseCandidateAnds)
    return collect.template operator()<LargeRefactorCandidate, true>();
  return collect.template operator()<RefactorCandidate, false>();
}

}  // namespace aig::gpu
