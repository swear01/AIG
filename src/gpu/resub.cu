#include "gpu/evaluate.hpp"

#include <algorithm>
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

// CPU resub visits each CSR row in node order. Use that same order for wide
// device searches so a bounded divisor list takes the same prefix.
__global__ void sort_resub_fanouts(resub_detail::GraphView graph, NodeId* fanouts) {
  const auto node = detail::thread_index();
  if (node >= graph.node_count) return;
  const auto begin = graph.fanout_begin[node], end = graph.fanout_begin[node + 1];
  if (end - begin > graph.fanout_limit()) return;
  for (auto i = begin + 1; i < end; ++i) {
    const auto value = fanouts[i];
    auto j = i;
    while (j > begin && fanouts[j - 1] > value) {
      fanouts[j] = fanouts[j - 1];
      --j;
    }
    fanouts[j] = value;
  }
}

template <unsigned MaxLeaves, unsigned Lanes, bool Screen = false>
__global__ void evaluate_resub_roots(resub_detail::GraphView graph, std::uint32_t max_depth,
                                     ResubSearchOptions options, std::uint32_t capacity,
                                     std::uint32_t* count, ResubCandidate* candidates,
                                     NodeId* pending, std::uint32_t pending_size,
                                     std::uint32_t* pending_count) {
  const auto index = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
  NodeId root;
  if constexpr (Lanes > 1) {
    if (index >= pending_size) return;
    root = pending[index];
  } else {
    root = graph.first_and + index;
    if (root >= graph.node_count) return;
  }
  RootCandidate candidate;
  bool needs_exact = false;
  if (!resub_detail::search_root<MaxLeaves, Lanes, Screen>(graph, root, max_depth, options,
                                                          candidate, &needs_exact)) {
    if constexpr (Screen) {
      if (needs_exact) pending[atomicAdd(pending_count, 1u)] = root;
    }
    return;
  }
  const auto slot = atomicAdd(count, 1u);
  if (slot >= capacity) return;
  auto& out = candidates[slot];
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
  if (options.max_leaves < 4 || options.max_leaves > 12 || options.max_new_nodes > 2) {
    return std::unexpected("GPU resub requires 4 <= K <= 12 and 0 <= N <= 2");
  }
  const auto ands = g.node_count - g.first_and;
  if (ands && g.node_count > (kMaxNodeId >> 1)) {
    return std::unexpected("GPU candidate old node IDs exceed the replacement reference limit");
  }
  if (auto status = matches_.reserve(3); !status) return status;
  auto* count = matches_.data();
  auto* selected = count + 1;
  auto* pending_count = count + 2;
  if (auto status = detail::check(cudaMemsetAsync(count, 0, 3 * sizeof(*count), stream),
                                  "initialize GPU candidate and winner counts"); !status)
    return status;
  if (!ands) {
    selected_view_ = {count, selected, nullptr, nullptr};
    return {};
  }

  const auto offsets = g.node_count + 1;
  const bool wide = options.max_leaves > 8;
  if (auto status = resub_fanouts_.reserve(2 * std::size_t{offsets} +
                                          (wide ? 3 : 2) * std::size_t{ands}); !status)
    return status;
  auto* cursor = resub_fanouts_.data();
  auto* begin = cursor + offsets;
  auto* fanouts = begin + offsets;
  auto* pending = wide ? fanouts + 2 * std::size_t{ands} : nullptr;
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
  const auto a = analysis.view();
  const resub_detail::GraphView input{g.fanin0, g.fanin1, a.fanout, a.level, a.rev_level,
                                     begin, fanouts, g.first_and, g.node_count};
  if (wide) {
    sort_resub_fanouts<<<blocks(g.node_count), kBlockSize, 0, stream>>>(input, fanouts);
    if (auto status = detail::check(cudaGetLastError(), "sort resub fanouts"); !status) return status;
  }
  const auto evaluate = [&](std::uint32_t capacity) -> Status {
    if (auto status = results_.reserve_released(std::size_t{capacity} * candidate_words); !status)
      return status;
    auto* candidates = reinterpret_cast<ResubCandidate*>(results_.data());
    if (!wide) {
      evaluate_resub_roots<8, 1><<<blocks(ands), kBlockSize, 0, stream>>>(
          input, max_depth, options, capacity, count, candidates, nullptr, 0, nullptr);
      return detail::check(cudaGetLastError(), "evaluate_resub_roots");
    }
    if (auto status = detail::check(cudaMemsetAsync(pending_count, 0, sizeof(*pending_count), stream),
                                    "reset GPU resub screen count"); !status) return status;
    evaluate_resub_roots<12, 1, true><<<blocks(ands), kBlockSize, 0, stream>>>(
        input, max_depth, options, capacity, count, candidates, pending, 0, pending_count);
    if (auto status = detail::check(cudaGetLastError(), "screen resub roots"); !status) return status;
    std::uint32_t survivors = 0;
    if (auto status = detail::copy_and_wait(&survivors, pending_count, sizeof(survivors),
                                           cudaMemcpyDeviceToHost, stream); !status) return status;
    if (survivors == 0) return {};
    const auto launch = [&]<unsigned MaxLeaves, unsigned Lanes>() {
      constexpr auto roots_per_block = kBlockSize / Lanes;
      const auto grid = survivors / roots_per_block + (survivors % roots_per_block != 0);
      evaluate_resub_roots<MaxLeaves, Lanes><<<grid, kBlockSize, 0, stream>>>(
          input, max_depth, options, capacity, count, candidates, pending, survivors, nullptr);
    };
    // Both exact kernels keep at most four 64-bit truth words per lane.
    if (options.max_leaves <= 10) launch.template operator()<10, 4>();
    else launch.template operator()<12, 16>();
    return detail::check(cudaGetLastError(), "verify wide resub roots");
  };
  // These bounds size scratch only. Replay the same snapshot if more roots
  // qualify than fit, before selecting any replacement.
  const auto existing_slots = results_.bytes() / sizeof(ResubCandidate);
  const auto estimated_slots = std::size_t{ands / 16 + 1};
  const auto capacity = static_cast<std::uint32_t>(
      std::min(std::size_t{ands}, std::max(estimated_slots, existing_slots)));
  if (auto status = evaluate(capacity); !status) return status;
  std::uint32_t candidates = 0;
  if (auto status = detail::copy_and_wait(&candidates, count, sizeof(candidates),
                                         cudaMemcpyDeviceToHost, stream); !status) return status;
  if (candidates == 0) {
    selected_view_ = {count, selected, nullptr, nullptr};
    return {};
  }
  if (candidates > capacity) {
    if (auto status = detail::check(cudaMemsetAsync(count, 0, sizeof(*count), stream),
                                    "reset GPU resub candidate count"); !status) return status;
    if (auto status = evaluate(candidates); !status) return status;
  }
  return detail::choose_candidates(g.node_count, candidates,
                                   reinterpret_cast<ResubCandidate*>(results_.data()), count, selected,
                                   claims_, selected_, true, selected_view_, stream, true);
}

}  // namespace aig::gpu
