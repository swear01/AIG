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
using RefactorCandidate = detail::SelectionCandidate<std::extent_v<decltype(Packed::own)>,
                                                     std::extent_v<decltype(Packed::prot)>>;
// sixteen, twenty, and twentythree never exceed 16 own nodes or 14 protected
// nodes. Keep that measured bound instead of the window maximum.
constexpr unsigned kSparseList = 16;
// Truth tables of up to ten leaves need 16 words. The 12-leaf kernel has a frame about
// 2.6 KiB larger, and the CUDA runtime keeps threads x frame resident after launch.
constexpr unsigned kSmallLeaves = 10;
constexpr unsigned kSmallWords = 1u << (kSmallLeaves - 6);

struct RefactorClaim {
  static constexpr bool kDeferRecords = true;
  struct MatchOnly { Match match; } replacement;
  std::uint32_t own_count = 0, prot_count = 0;
  NodeId own[kSparseList]{};
  NodeId prot[kSparseList]{};
};

template <unsigned Words>
__global__ void rebuild_refactor_winners(View graph, detail::HashView hash, unsigned max_leaves,
                                         std::uint32_t max_depth, bool zero_gain,
                                         unsigned first_cut_leaves, const RefactorClaim* claims,
                                         const std::uint32_t* slots, std::uint32_t winners,
                                         ReplacementRecord* records) {
  const auto i = detail::thread_index();
  if (i >= winners) return;
  const auto& claim = claims[slots[i]];
  PackedReplacement<kLocalAndCapacity> packed;
  const auto lookup = [&](Lit a, Lit b) { return hash.find(a, b); };
  if (!refactor_detail::evaluate_root<std::remove_cv_t<decltype(lookup)>, kLocalAndCapacity, Words>(
          graph, claim.replacement.match.root, max_leaves, max_depth, zero_gain, kLocalAndCapacity,
          lookup, packed, first_cut_leaves)) {
    auto& replacement = records[i];
    replacement = {};
    replacement.match = claim.replacement.match;
    replacement.match.gain = -0x7fffffff;
    replacement.and_count = 0;
    return;
  }
  auto& replacement = records[i];
  replacement.match = claim.replacement.match;
  replacement.output = packed.output;
  replacement.and_count = packed.n_local;
  for (unsigned n = 0; n < packed.n_local && n < kLocalAndCapacity; ++n) {
    replacement.ands[2 * n] = packed.ands[n][0];
    replacement.ands[2 * n + 1] = packed.ands[n][1];
  }
}

template <unsigned Words, class Evaluation, class Candidate>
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
  if (!refactor_detail::evaluate_root<std::remove_cv_t<decltype(lookup)>, Evaluation::kCapacity,
                                      Words>(graph, root, max_leaves, max_depth, zero_gain,
                                             kLocalAndCapacity, lookup, packed,
                                             first_cut_leaves)) return;
  if (packed.n_local > kLocalAndCapacity) return;
  constexpr auto own_capacity = std::extent_v<decltype(Candidate::own)>;
  constexpr auto prot_capacity = std::extent_v<decltype(Candidate::prot)>;
  if (packed.n_own > own_capacity || packed.n_prot > prot_capacity) return;

  const auto slot = atomicAdd(count, 1u);
  if (slot >= capacity) return;
  auto& candidate = candidates[slot];
  candidate.replacement.match = {root, static_cast<std::int32_t>(packed.gain), packed.new_level, 0, 0};
  if constexpr (!Candidate::kDeferRecords) {
    auto& replacement = candidate.replacement;
    replacement.output = packed.output;
    replacement.and_count = packed.n_local;
    for (unsigned i = 0; i < packed.n_local; ++i) {
      replacement.ands[2 * i] = packed.ands[i][0];
      replacement.ands[2 * i + 1] = packed.ands[i][1];
    }
  }
  candidate.own_count = packed.n_own;
  candidate.prot_count = packed.n_prot;
  for (unsigned i = 0; i < packed.n_own; ++i) candidate.own[i] = packed.own[i];
  for (unsigned i = 0; i < packed.n_prot; ++i) candidate.prot[i] = packed.prot[i];
}

// The refactor kernels' stack frames make the CUDA runtime keep frame x resident threads of
// local memory (about 1 GiB on a 4090) until the limit is lowered. Return it once the pass is
// done by restoring the limit seen on entry; the next launch grows the reservation again, which costs a few milliseconds, so only
// graphs large enough to care pay for it.
constexpr std::uint32_t kReleaseStackAnds = 1u << 20;
struct StackRelease {
  cudaStream_t stream;
  bool enabled;
  std::size_t limit = 1024;
  StackRelease(cudaStream_t s, bool on) : stream(s), enabled(on) {
    if (enabled && cudaDeviceGetLimit(&limit, cudaLimitStackSize) != cudaSuccess) enabled = false;
  }
  ~StackRelease() {
    if (!enabled) return;
    cudaStreamSynchronize(stream);
    cudaDeviceSetLimit(cudaLimitStackSize, limit);
  }
};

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

  const StackRelease release{stream, ands >= kReleaseStackAnds};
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
          ? results_.reserve_released(words) : results_.reserve(words);
      if (!status) return status;
      auto* records = reinterpret_cast<Candidate*>(results_.data());
      const auto launch = [&]<unsigned Words>() {
        evaluate_refactor_roots<Words, Evaluation><<<detail::blocks(ands), detail::kBlockSize, 0, stream>>>(
            view, hash, max_leaves, max_depth, zero_gain, first_cut_leaves, capacity, count, records, active);
      };
      if (max_leaves <= kSmallLeaves) launch.template operator()<kSmallWords>();
      else launch.template operator()<refactor_detail::kMaxWords>();
      return detail::check(cudaGetLastError(), "evaluate_refactor_roots");
    };
    std::uint32_t size = ands;
    if constexpr (Sparse) {
      // The stored record is much larger than a root, so the first pass over a graph only
      // counts. Later passes size the record from the density the last pass observed and
      // rerun with the exact count only when that guess was too small.
      auto& seen = refactor_density_[zero_gain ? 1 : 0];
      const bool similar = seen.per_2_20 != 0 && seen.leaves == max_leaves &&
                           std::uint64_t{ands} * 2 >= seen.ands &&
                           std::uint64_t{seen.ands} * 2 >= ands;
      std::uint32_t capacity = 0;
      // The guess is at most the old zero-gain estimate of 9/16 of the roots.
      if (similar)
        capacity = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            std::uint64_t{ands} * 9 / 16,
            (((std::uint64_t{ands} * seen.per_2_20) >> 20) * 5 / 4) + 1024));
      if (auto status = evaluate(capacity); !status) return status;
      if (auto status = detail::copy_and_wait(&size, count, sizeof(size), cudaMemcpyDeviceToHost,
                                             stream); !status) return status;
      seen = {(std::uint64_t{size} << 20) / ands + 1, ands, max_leaves};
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
                                     selected_, true, selected_view_, stream, Sparse);
  };
  if (ands < detail::kSparseCandidateAnds)
    return collect.template operator()<RefactorCandidate, false>();
  if (auto status = collect.template operator()<RefactorClaim, true>(); !status) return status;
  std::uint32_t winners = 0;
  if (auto status = detail::copy_and_wait(&winners, selected, sizeof(winners),
                                          cudaMemcpyDeviceToHost, stream);
      !status) return status;
  if (winners == 0) return {};
  const auto nodes = g.node_count;
  std::uint32_t* saved = nullptr;
  if (auto status = detail::check(cudaMalloc(&saved, (nodes + winners) * sizeof(*saved)),
                                  "cudaMalloc");
      !status) return status;
  if (auto status = detail::copy_and_wait(saved, selected_.data(), (nodes + winners) * sizeof(*saved),
                                          cudaMemcpyDeviceToDevice, stream);
      !status) {
    cudaStreamSynchronize(stream);
    cudaFree(saved);
    return status;
  }
  const auto record_words = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
  if (auto status = claims_.discard(); !status) {
    cudaStreamSynchronize(stream);
    cudaFree(saved);
    return status;
  }
  if (auto status = selected_.reserve_released(nodes + std::size_t{winners} * record_words);
      !status) {
    cudaStreamSynchronize(stream);
    cudaFree(saved);
    return status;
  }
  if (auto status = detail::copy_and_wait(selected_.data(), saved, nodes * sizeof(*saved),
                                          cudaMemcpyDeviceToDevice, stream);
      !status) {
    cudaStreamSynchronize(stream);
    cudaFree(saved);
    return status;
  }
  auto* records = reinterpret_cast<ReplacementRecord*>(selected_.data() + nodes);
  const auto rebuild = [&]<unsigned Words>() {
    rebuild_refactor_winners<Words><<<detail::blocks(winners), detail::kBlockSize, 0, stream>>>(
        view, hash, max_leaves, max_depth, zero_gain, first_cut_leaves,
        reinterpret_cast<const RefactorClaim*>(results_.data()), saved + nodes, winners, records);
  };
  if (max_leaves <= kSmallLeaves) rebuild.template operator()<kSmallWords>();
  else rebuild.template operator()<refactor_detail::kMaxWords>();
  if (auto status = detail::check(cudaGetLastError(), "rebuild_refactor_winners"); !status) {
    cudaStreamSynchronize(stream);
    cudaFree(saved);
    return status;
  }
  if (auto status = detail::check(cudaFree(saved), "cudaFree"); !status)
    return status;
  selected_view_.records = records;
  selected_view_.winner_by_root = selected_.data();
  return {};
}

}  // namespace aig::gpu
