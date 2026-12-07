#include "gpu/evaluate.hpp"

#include <cub/device/device_scan.cuh>
#include <type_traits>

#include "choose.cuh"
#include "search_core.hpp"

namespace aig::gpu {
namespace {

using detail::blocks;
using detail::kBlockSize;
using resub_detail::RootCandidate;
using ResubCandidate = detail::SelectionCandidate<std::extent_v<decltype(RootCandidate::own)>,
                                                  std::extent_v<decltype(RootCandidate::prot)>>;
static_assert(sizeof(ResubCandidate) % sizeof(std::uint32_t) == 0);
static_assert(sizeof(RootCandidate::ands) <= sizeof(ReplacementRecord::ands));

// Only ANDs occur in the fanout index. PO references stay in the analysis
// counts used by MFFC extraction.
template <bool Scatter>
__global__ void fanout_index(AigView graph, std::uint32_t* cursor,
                             const std::uint32_t* begin, NodeId* fanouts) {
  const auto node = graph.first_and + detail::thread_index();
  if (node >= graph.node_count) return;
  const NodeId fanins[] = {graph.fanin0[node] >> 1, graph.fanin1[node] >> 1};
  for (const auto fanin : fanins) {
    const auto index = atomicAdd(cursor + fanin, 1u);
    if constexpr (Scatter) fanouts[begin[fanin] + index] = node;
  }
}

__global__ void evaluate_resub_roots(resub_detail::GraphView graph, std::uint32_t max_depth,
                                     ResubSearchOptions options, std::uint32_t* count,
                                     ResubCandidate* candidates) {
  const auto root = graph.first_and + detail::thread_index();
  if (root >= graph.node_count) return;
  RootCandidate candidate;
  if (!resub_detail::search_root(graph, root, max_depth, options, candidate)) return;
  auto& out = candidates[atomicAdd(count, 1u)];
  out.replacement = {.match = {root, candidate.gain, candidate.new_level, 0, 0},
                     .output = candidate.output, .and_count = candidate.n_local, .ands = {}};
  for (std::uint32_t i = 0; i < candidate.n_local; ++i) {
    out.replacement.ands[2 * i] = candidate.ands[i][0];
    out.replacement.ands[2 * i + 1] = candidate.ands[i][1];
  }
  out.own_count = candidate.n_own;
  out.prot_count = candidate.n_prot;
  for (std::uint32_t i = 0; i < out.own_count; ++i) out.own[i] = candidate.own[i];
  for (std::uint32_t i = 0; i < out.prot_count; ++i) out.prot[i] = candidate.prot[i];
}

}  // namespace

Status CandidateEvaluator::run_resub_device(const DeviceAig& graph, const DeviceAnalysis& analysis,
                                            std::uint32_t max_depth,
                                            const ResubSearchOptions& options, cudaStream_t stream) {
  selected_view_ = {};
  const auto g = graph.view();
  if (!g.node_count || !analysis.view().node_count || analysis.revision_ != graph.revision_) {
    return std::unexpected("GPU resub requires analysis of the current graph");
  }
  if (options.max_leaves < 4 || options.max_leaves > 8 || options.max_new_nodes > 2) {
    return std::unexpected("GPU resub requires 4 <= K <= 8 and 0 <= N <= 2");
  }
  const auto ands = g.node_count - g.first_and;
  if (ands && g.node_count > (kMaxNodeId >> 1)) {
    return std::unexpected("GPU candidate old node IDs exceed the replacement reference limit");
  }
  if (auto status = matches_.reserve(2); !status) return status;
  auto* count = matches_.data();
  auto* selected = count + 1;
  if (auto status = detail::check(cudaMemsetAsync(count, 0, 2 * sizeof(*count), stream),
                                  "initialize GPU candidate and winner counts"); !status)
    return status;
  if (!ands) {
    selected_view_ = {count, selected, nullptr, nullptr};
    return {};
  }

  const auto offsets = g.node_count + 1;
  if (auto status = resub_fanouts_.reserve(2 * std::size_t{offsets} + 2 * std::size_t{ands}); !status)
    return status;
  auto* cursor = resub_fanouts_.data();
  auto* begin = cursor + offsets;
  auto* fanouts = begin + offsets;
  const auto clear_cursor = [&] {
    return detail::check(cudaMemsetAsync(cursor, 0, offsets * sizeof(*cursor), stream),
                         "initialize GPU fanout cursors");
  };
  if (auto status = clear_cursor(); !status) return status;
  fanout_index<false><<<blocks(ands), kBlockSize, 0, stream>>>(g, cursor, nullptr, nullptr);
  if (auto status = detail::check(cudaGetLastError(), "count resub fanouts"); !status) return status;
  std::size_t scan_bytes = 0;
  const auto scan = [&](void* scratch) {
    return detail::check(cub::DeviceScan::ExclusiveSum(scratch, scan_bytes, cursor, begin, offsets,
                                                       stream), "scan resub fanouts");
  };
  if (auto status = scan(nullptr); !status) return status;
  constexpr auto word_bytes = sizeof(std::uint32_t);
  const auto scan_words = (scan_bytes + word_bytes - 1) / word_bytes;
  if (auto status = resub_scan_.reserve(scan_words); !status) return status;
  if (auto status = scan(resub_scan_.data()); !status) return status;
  if (auto status = clear_cursor(); !status) return status;
  fanout_index<true><<<blocks(ands), kBlockSize, 0, stream>>>(g, cursor, begin, fanouts);
  if (auto status = detail::check(cudaGetLastError(), "scatter resub fanouts"); !status) return status;

  constexpr auto candidate_words = sizeof(ResubCandidate) / sizeof(std::uint32_t);
  if (auto status = results_.reserve_released(std::size_t{ands} * candidate_words); !status)
    return status;
  auto* candidates = reinterpret_cast<ResubCandidate*>(results_.data());
  const auto a = analysis.view();
  const resub_detail::GraphView input{g.fanin0, g.fanin1, a.fanout, a.level, a.rev_level,
                                     begin, fanouts, g.first_and, g.node_count};
  evaluate_resub_roots<<<blocks(ands), kBlockSize, 0, stream>>>(input, max_depth, options, count,
                                                               candidates);
  if (auto status = detail::check(cudaGetLastError(), "evaluate_resub_roots"); !status) return status;
  return detail::choose_candidates(g.node_count, ands, candidates, count, selected, claims_,
                                   selected_, true, selected_view_, stream);
}

}  // namespace aig::gpu
