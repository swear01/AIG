#include "gpu/evaluate.hpp"

#include <algorithm>
#include <cub/device/device_scan.cuh>
#include <type_traits>

#include "choose.cuh"
#include "resub/search_core.hpp"

namespace aig::gpu {
namespace {

using detail::blocks;
using detail::kBlockSize;
using resub_detail::FanoutEdge;
using resub_detail::RootCandidate;
using ResubCandidate = detail::SelectionCandidate<std::extent_v<decltype(RootCandidate::own)>,
                                                  std::extent_v<decltype(RootCandidate::prot)>,
                                                  true>;
static_assert(sizeof(ResubCandidate) % sizeof(std::uint32_t) == 0);
static_assert(sizeof(RootCandidate::ands) <= sizeof(ReplacementRecord::ands));

// Only ANDs occur in the fanout index. PO references stay in the analysis
// counts used by MFFC extraction.
// Removed nodes of a follow-up round (an invalid fanin) stay out of the index.
template <bool Scatter>
__global__ void fanout_index(AigView graph, std::uint32_t* cursor, const std::uint32_t* begin,
                             FanoutEdge* fanouts) {
  const auto node = graph.first_and + detail::thread_index();
  if (node >= graph.node_count || graph.fanin0[node] == kLitInvalid) return;
  const auto a = graph.fanin0[node], b = graph.fanin1[node];
  const auto put = [&](Lit input, Lit sibling) {
    const auto id = lit_id(input);
    const auto index = atomicAdd(cursor + id, 1u);
    if constexpr (Scatter)
      fanouts[begin[id] + index] = FanoutEdge::make(node, input, sibling);
  };
  put(a, b);
  put(b, a);
}

// CPU resub visits each CSR row in node order. Use that same order for wide
// device searches so a bounded divisor list takes the same prefix.
__global__ void sort_resub_fanouts(resub_detail::GraphView graph, FanoutEdge* fanouts) {
  const auto node = detail::thread_index();
  if (node >= graph.node_count) return;
  const auto begin = graph.fanout_begin[node], end = graph.fanout_begin[node + 1];
  if (end - begin > graph.fanout_limit()) return;
  for (auto i = begin + 1; i < end; ++i) {
    const auto value = fanouts[i];
    auto j = i;
    while (j > begin && fanouts[j - 1].user > value.user) {
      fanouts[j] = fanouts[j - 1];
      --j;
    }
    fanouts[j] = value;
  }
}

// Working arrays of the root kernels, in a device buffer instead of the thread stack. The
// runtime reserves the largest kernel frame for every thread the device can hold, while
// register pressure limits how many threads can actually be resident.
//
// Window arrays interleave lanes at each index. Truth words for the same index and
// lane stay together. Each thread also has contiguous literal lists after the rows.
struct WarpRows {
  static constexpr std::uint32_t kLanes = 32;
  std::uint8_t* rows;
  std::uint32_t lane;
  // The unate and factor lists of this thread, contiguous.
  std::uint16_t* lists;

  template <class T>
  struct Strided {
    T* first;
    __device__ T& operator[](std::uint32_t i) const { return first[std::size_t{i} * kLanes]; }
  };
  template <class T>
  __device__ Strided<T> list(std::uint32_t offset) const {
    return {reinterpret_cast<T*>(rows + std::size_t{offset} * kLanes + lane * sizeof(T))};
  }
};

struct WarpStore : WarpRows {
  // The widest lane truth table of any kernel.
  static constexpr std::uint32_t kTruthWords = 4;
  // The slot words start at the base, then come the 32-bit IDs and bytes.
  static constexpr std::uint32_t kSlot = 0;
  static constexpr std::uint32_t kId = kSlot + resub_detail::kSlots;
  static constexpr std::uint32_t kInside =
      kId + (resub_detail::kMaxWindowNodes + 1) * sizeof(NodeId);
  static constexpr std::uint32_t kLeaf = kInside + resub_detail::kMaxWindowAnds;
  static constexpr std::uint32_t kFanin = kLeaf + resub_detail::kMaxLeaves;
  static constexpr std::uint32_t kRemaining = kFanin + 2 * (resub_detail::kMaxConeNodes + 1);
  static constexpr std::uint32_t kDivisor = kRemaining + resub_detail::kMaxWindowNodes + 1;
  // The truth and sample rows are last so launches can omit unused storage.
  // K <= 6 needs only one word per table. N=0 skips pair samples.
  static constexpr std::uint32_t kTruth = (kDivisor + resub_detail::kMaxDivisors + 7) / 8 * 8;
  static constexpr std::uint32_t kTruthBytes =
      (resub_detail::kMaxWindowNodes + 1) * sizeof(std::uint64_t);
  static constexpr std::uint32_t kSample = kTruth + kTruthWords * kTruthBytes;
  static constexpr std::uint32_t kBytes =
      kSample + ((resub_detail::kMaxWindowNodes + 1) * sizeof(std::uint32_t) + 7) / 8 * 8;
  static constexpr std::uint32_t warp_words(unsigned leaves, unsigned new_nodes) {
    const auto bytes = leaves <= 6 ? kTruth + kTruthBytes : new_nodes == 0 ? kSample : kBytes;
    return bytes * kLanes / sizeof(std::uint32_t);
  }

  struct WindowArrays {
    WarpRows store;
    __device__ explicit WindowArrays(WarpRows s) : store(s) {
      // The hash slots are grouped by eight so a lane clears them a word at a time.
      const auto words = store.list<std::uint64_t>(kSlot);
      for (std::uint32_t i = 0; i < resub_detail::kSlots / 8; ++i) words[i] = 0;
    }
    __device__ NodeId& id(std::uint32_t i) const { return store.list<NodeId>(kId)[i]; }
    __device__ std::uint8_t& slot(std::uint32_t i) const {
      return reinterpret_cast<std::uint8_t*>(&store.list<std::uint64_t>(kSlot)[i >> 3])[i & 7];
    }
    __device__ std::uint8_t& inside(std::uint32_t i) const {
      return store.list<std::uint8_t>(kInside)[i];
    }
    __device__ std::uint8_t& leaf(std::uint32_t i) const {
      return store.list<std::uint8_t>(kLeaf)[i];
    }
    __device__ std::uint8_t& fanin(std::uint32_t i, std::uint32_t side) const {
      return store.list<std::uint8_t>(kFanin)[2 * i + side];
    }
    __device__ std::uint8_t& remaining(std::uint32_t i) const {
      return store.list<std::uint8_t>(kRemaining)[i];
    }
  };

  template <std::uint32_t Words>
  struct MatchArrays {
    static_assert(Words <= kTruthWords);
    using List = std::uint16_t*;
    WarpRows store;
    __device__ explicit MatchArrays(WarpRows s) : store(s) {}
    __device__ std::uint64_t& truth(std::uint32_t i, std::uint32_t word) const {
      return reinterpret_cast<std::uint64_t*>(store.rows + std::size_t{kTruth} * kLanes)
          [(std::size_t{i} * kLanes + store.lane) * Words + word];
    }
    __device__ std::uint8_t& divisor(std::uint32_t i) const {
      return store.list<std::uint8_t>(kDivisor)[i];
    }
    __device__ std::uint32_t& sample(std::uint32_t i) const {
      return store.list<std::uint32_t>(kSample)[i];
    }
    __device__ List unates(std::uint32_t phase) const {
      return store.lists + phase * resub_detail::kMaxDivisors;
    }
    __device__ List factors() const { return store.lists + 2 * resub_detail::kMaxDivisors; }
  };
};
static_assert(WarpStore::kSlot % 8 == 0 && WarpStore::kId % 4 == 0);

// Each resident block holds one scratch slot. We need at most the smaller of
// the resident block limit and the largest grid for this set of roots.
struct ScratchSlots {
  std::uint32_t* rows;
  std::uint32_t* busy;
  // Keep the lists off the thread stack. Rare device faults were observed when
  // passing pointers to frame-local lists through the search.
  std::uint32_t* lists;
  std::uint32_t count;
  std::uint32_t warp_words;
  std::uint32_t list_words;  // per thread
};

// Shared memory of a root kernel block: the index of the slot it holds.
constexpr std::size_t kSlotBytes = sizeof(std::uint32_t);

// The roots a one-lane kernel evaluates: the listed ones, or every AND when there is no
// list. `found` marks each root that has a candidate.
struct RootList {
  const NodeId* roots;
  std::uint32_t count;
  std::uint8_t* found;
};

template <unsigned MaxLeaves, unsigned Lanes, bool Screen, bool Odc>
__device__ void evaluate_resub_root(resub_detail::GraphView graph, std::uint32_t max_depth,
                                    const ResubSearchOptions& options, std::uint32_t capacity,
                                    std::uint32_t* count, ResubCandidate* candidates,
                                    NodeId* pending, std::uint32_t pending_size,
                                    std::uint32_t* pending_count, RootList list, WarpStore store) {
  const auto index = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
  NodeId root;
  if constexpr (Lanes > 1) {
    if (index >= pending_size) return;
    root = pending[index];
  } else if (list.roots) {
    if (index >= list.count) return;
    root = list.roots[index];
  } else {
    root = graph.first_and + index;
    if (root >= graph.node_count) return;
  }
  RootCandidate candidate;
  bool needs_exact = false;
  if (!resub_detail::search_root<MaxLeaves, Lanes, Screen, WarpStore, Odc>(
          graph, root, max_depth, options, candidate, &needs_exact, store)) {
    if constexpr (Screen) {
      if (needs_exact) pending[atomicAdd(pending_count, 1u)] = root;
    }
    return;
  }
  if (list.found) list.found[root] = 1;
  const auto slot = atomicAdd(count, 1u);
  if (slot >= capacity) return;
  auto& out = candidates[slot];
  // A replacement that relies on don't-cares lists its fanout window after the MFFC and
  // flags the root as exclusive, so no other winner reads or rewrites any of them. The
  // side nodes its simulation read follow, counted in sub, and are protected.
  const auto exclusive = std::uint32_t{candidate.n_zone != 0};
  out.replacement = {.match = {root, candidate.gain, candidate.new_level, exclusive,
                               candidate.n_read},
                     .output = candidate.output, .and_count = candidate.n_local, .ands = {}};
  for (std::uint32_t i = 0; i < candidate.n_local; ++i) {
    out.replacement.ands[2 * i] = candidate.ands[i][0];
    out.replacement.ands[2 * i + 1] = candidate.ands[i][1];
  }
  out.own_count = candidate.n_own + candidate.n_zone;
  out.prot_count = candidate.n_prot;
  for (std::uint32_t i = 0; i < out.own_count + candidate.n_read; ++i) out.own[i] = candidate.own[i];
  for (std::uint32_t i = 0; i < out.prot_count; ++i) out.prot[i] = candidate.prot[i];
}

// Odc instantiates the don't-care window only for -F above zero. Its spills grow the
// frame past the stack reserve the other kernels keep.
template <unsigned MaxLeaves, unsigned Lanes, bool Screen, bool Odc>
__global__ void evaluate_resub_roots(resub_detail::GraphView graph, std::uint32_t max_depth,
                                     ResubSearchOptions options, std::uint32_t capacity,
                                     std::uint32_t* count, ResubCandidate* candidates,
                                     NodeId* pending, std::uint32_t pending_size,
                                     std::uint32_t* pending_count, RootList list,
                                     ScratchSlots scratch) {
  extern __shared__ std::uint32_t held[];
  if (threadIdx.x == 0) {
    auto slot = blockIdx.x % scratch.count;
    while (atomicCAS(scratch.busy + slot, 0u, 1u) != 0) {
      slot = slot + 1 == scratch.count ? 0 : slot + 1;
    }
    held[0] = slot;
  }
  __syncthreads();
  const auto slot = held[0];
  constexpr auto warps = kBlockSize / WarpStore::kLanes;
  auto* const lists = reinterpret_cast<std::uint16_t*>(
      scratch.lists + (std::size_t{slot} * kBlockSize + threadIdx.x) * scratch.list_words);
  const WarpStore store{{reinterpret_cast<std::uint8_t*>(
                               scratch.rows +
                               (std::size_t{slot} * warps + threadIdx.x / WarpStore::kLanes) *
                                   scratch.warp_words),
                           threadIdx.x % WarpStore::kLanes, lists}};
  evaluate_resub_root<MaxLeaves, Lanes, Screen, Odc>(graph, max_depth, options, capacity, count,
                                                candidates, pending, pending_size, pending_count,
                                                list, store);
  // The next holder of the slot may run on another multiprocessor. Every thread makes its
  // own writes visible to the device before the slot is returned.
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) atomicExch(scratch.busy + slot, 0u);
}

}  // namespace

Status CandidateEvaluator::run_resub_device(const DeviceAig& graph, const DeviceAnalysis& analysis,
                                            std::uint32_t max_depth,
                                            const ResubSearchOptions& options, cudaStream_t stream,
                                            std::uint8_t* found) {
  selected_view_ = {};
  if (!graph.view().node_count || !analysis.view().node_count ||
      analysis.revision_ != graph.revision_) {
    return std::unexpected("GPU resub requires analysis of the current graph");
  }
  std::uint32_t candidates = 0;
  return resub_core(graph.view(), analysis.view(), max_depth, options, nullptr, 0, found,
                    graph.view().node_count, false, stream, candidates);
}

Status CandidateEvaluator::resub_followup(const FollowupInput& in, std::uint32_t max_depth,
                                          const ResubSearchOptions& options,
                                          std::uint32_t& candidates) {
  // Rounds keep exact replacements only: a don't-care window is not part of the conflict
  // rules of the in-place commit.
  auto exact = options;
  exact.odc_levels = 0;
  exact.zero_gain = false;
  return resub_core(in.graph, in.analysis, max_depth, exact, in.roots, in.count, in.found,
                    in.capacity, true, nullptr, candidates);
}

Status CandidateEvaluator::resub_core(AigView g, AnalysisView a, std::uint32_t max_depth,
                                      const ResubSearchOptions& options, const NodeId* roots,
                                      std::uint32_t root_count, std::uint8_t* found,
                                      std::uint32_t select_nodes, bool follow_up,
                                      cudaStream_t stream, std::uint32_t& candidates) {
  selected_view_ = {};
  candidates = 0;
  if (options.max_leaves < 4 || options.max_leaves > 12 || options.max_new_nodes > 2) {
    return std::unexpected("GPU resub requires 4 <= K <= 12 and 0 <= N <= 2");
  }
  const auto ands = g.node_count - g.first_and;
  if (ands && g.node_count > (kMaxNodeId >> 1)) {
    return std::unexpected("GPU candidate old node IDs exceed the replacement reference limit");
  }
  // The roots the one-lane kernels visit.
  const auto visited = roots ? root_count : ands;
  if (auto status = matches_.reserve(3); !status) return status;
  auto* count = matches_.data();
  auto* selected = count + 1;
  auto* pending_count = count + 2;
  if (auto status = detail::check(cudaMemsetAsync(count, 0, 3 * sizeof(*count), stream),
                                  "initialize GPU candidate and winner counts"); !status)
    return status;
  if (!visited) {
    selected_view_ = {count, selected, nullptr, nullptr};
    return {};
  }
  const RootList list{roots, root_count, found};

  const auto offsets = g.node_count + 1;
  const bool wide = options.max_leaves > 8;
  // Search (including any replay) finishes before selection needs its
  // claim tables. Borrow that buffer for the cursors, offsets and edges.
  constexpr auto edge_words = sizeof(FanoutEdge) / sizeof(std::uint32_t);
  static_assert(sizeof(FanoutEdge) == 2 * sizeof(std::uint32_t));
  const auto index_words = 2 * std::size_t{offsets} + 2 * std::size_t{ands} * edge_words;
  if (auto status = claims_.reserve_released(index_words); !status) return status;
  auto* cursor = claims_.data();
  auto* begin = cursor + offsets;
  auto* fanouts = reinterpret_cast<FanoutEdge*>(begin + offsets);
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

  // Scatter is the last user of the CSR cursors. The screen can queue at most
  // one root per AND there, even when a larger candidate allocation needs a replay.
  auto* pending = wide ? cursor : nullptr;
  constexpr auto candidate_words = sizeof(ResubCandidate) / sizeof(std::uint32_t);
  const resub_detail::GraphView input{g.fanin0, g.fanin1, a.fanout, a.level, a.rev_level,
                                     begin, fanouts, g.first_and, g.node_count, follow_up};
  if (wide) {
    sort_resub_fanouts<<<blocks(g.node_count), kBlockSize, 0, stream>>>(input, fanouts);
    if (auto status = detail::check(cudaGetLastError(), "sort resub fanouts"); !status) return status;
  }
  // One scratch slot per block the device can keep resident, for the kernel that fits most.
  int device = 0, processors = 0, resident = 0;
  if (auto status = detail::check(cudaGetDevice(&device), "cudaGetDevice"); !status) return status;
  if (auto status = detail::check(
          cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device),
          "cudaDeviceGetAttribute"); !status) return status;
  for (const auto kernel :
       {evaluate_resub_roots<8, 1, false, false>, evaluate_resub_roots<12, 1, true, false>,
        evaluate_resub_roots<10, 4, false, false>, evaluate_resub_roots<12, 16, false, false>,
        evaluate_resub_roots<8, 1, false, true>, evaluate_resub_roots<12, 1, true, true>,
        evaluate_resub_roots<10, 4, false, true>, evaluate_resub_roots<12, 16, false, true>}) {
    int fit = 0;
    if (auto status = detail::check(
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit, kernel, kBlockSize, kSlotBytes),
            "cudaOccupancyMaxActiveBlocksPerMultiprocessor"); !status) return status;
    resident = std::max(resident, fit);
  }
  // The screen uses one lane per root. Even if every root survives, the
  // exact search needs only four or sixteen lanes per root.
  const auto lanes = !wide ? 1u : options.max_leaves <= 10 ? 4u : 16u;
  const auto max_grid = (std::size_t{visited} * lanes + kBlockSize - 1) / kBlockSize;
  const auto slots = std::min(max_grid, static_cast<std::size_t>(processors) * resident);
  if (slots == 0) return std::unexpected("GPU resub kernels do not fit the device");
  const auto warp_words = WarpStore::warp_words(options.max_leaves, options.max_new_nodes);
  const auto slot_words = (kBlockSize / WarpStore::kLanes) * warp_words;
  // The lists follow the rows, and the busy flags follow the lists.
  // N=0 never enumerates pairs, N=1 reuses one list across phases, and
  // N=2 needs both unate lists plus the inner factors.
  constexpr std::uint32_t words_per_list =
      resub_detail::kMaxDivisors * sizeof(std::uint16_t) / word_bytes;
  static_assert(resub_detail::kMaxDivisors % 2 == 0);
  const auto list_count = options.max_new_nodes == 2 ? 3u : options.max_new_nodes;
  const auto per_thread = list_count * words_per_list;
  const auto list_words = std::size_t{kBlockSize} * per_thread;
  if (auto status = kernel_scratch_.reserve_released(slots * (slot_words + list_words + 1));
      !status)
    return status;
  auto* const lists = kernel_scratch_.data() + slots * slot_words;
  const ScratchSlots scratch{kernel_scratch_.data(), lists + slots * list_words, lists,
                             static_cast<std::uint32_t>(slots), warp_words, per_thread};
  if (auto status = detail::check(
          cudaMemsetAsync(scratch.busy, 0, slots * sizeof(*scratch.busy), stream),
          "initialize GPU resub scratch slots"); !status) return status;
  const auto evaluate_with = [&]<bool Odc>(std::uint32_t capacity) -> Status {
    if (auto status = results_.reserve_released(std::size_t{capacity} * candidate_words); !status)
      return status;
    auto* candidates = reinterpret_cast<ResubCandidate*>(results_.data());
    if (!wide) {
      evaluate_resub_roots<8, 1, false, Odc><<<blocks(visited), kBlockSize, kSlotBytes, stream>>>(
          input, max_depth, options, capacity, count, candidates, nullptr, 0, nullptr, list,
          scratch);
      return detail::check(cudaGetLastError(), "evaluate_resub_roots");
    }
    if (auto status = detail::check(cudaMemsetAsync(pending_count, 0, sizeof(*pending_count), stream),
                                    "reset GPU resub screen count"); !status) return status;
    evaluate_resub_roots<12, 1, true, Odc><<<blocks(visited), kBlockSize, kSlotBytes, stream>>>(
        input, max_depth, options, capacity, count, candidates, pending, 0, pending_count, list,
        scratch);
    if (auto status = detail::check(cudaGetLastError(), "screen resub roots"); !status) return status;
    std::uint32_t survivors = 0;
    if (auto status = detail::copy_and_wait(&survivors, pending_count, sizeof(survivors),
                                           cudaMemcpyDeviceToHost, stream); !status) return status;
    if (survivors == 0) return {};
    const auto launch = [&]<unsigned MaxLeaves, unsigned Lanes>() {
      constexpr auto roots_per_block = kBlockSize / Lanes;
      const auto grid = survivors / roots_per_block + (survivors % roots_per_block != 0);
      evaluate_resub_roots<MaxLeaves, Lanes, false, Odc><<<grid, kBlockSize, kSlotBytes, stream>>>(
          input, max_depth, options, capacity, count, candidates, pending, survivors, nullptr,
          list, scratch);
    };
    // Both exact kernels keep at most four 64-bit truth words per lane.
    if (options.max_leaves <= 10) launch.template operator()<10, 4>();
    else launch.template operator()<12, 16>();
    return detail::check(cudaGetLastError(), "verify wide resub roots");
  };
  const auto evaluate = [&](std::uint32_t capacity) {
    return options.odc_levels != 0 ? evaluate_with.template operator()<true>(capacity)
                                   : evaluate_with.template operator()<false>(capacity);
  };
  // These bounds size scratch only. Replay the same snapshot if more roots
  // qualify than fit, before selecting any replacement.
  const auto existing_slots = results_.bytes() / sizeof(ResubCandidate);
  const auto estimated_slots = std::size_t{visited / 16 + 1};
  const auto capacity = static_cast<std::uint32_t>(
      std::min(std::size_t{visited}, std::max(estimated_slots, existing_slots)));
  if (auto status = evaluate(capacity); !status) return status;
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
  auto* records = reinterpret_cast<ResubCandidate*>(results_.data());
  if (follow_up) {
    return detail::choose_candidates(select_nodes, candidates, records, count, selected, claims_,
                                     selected_, false, selected_view_, nullptr, false, true);
  }
  return detail::choose_candidates(select_nodes, candidates, records, count, selected, claims_,
                                   selected_, true, selected_view_, stream, true);
}

}  // namespace aig::gpu
