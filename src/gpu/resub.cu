#include "gpu/evaluate.hpp"

#include <algorithm>
#include <cub/device/device_scan.cuh>
#include <type_traits>

#include "choose.cuh"
#include "fanout.cuh"
#include "resub/search_core.hpp"
#include "root_order.cuh"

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

// The analysis includes POs for MFFC extraction. The search index only lists ANDs.
__global__ void remove_outputs(AigView g, std::uint32_t* uses) {
  const auto i = detail::thread_index();
  if (i < g.po_count) detail::remove_output(uses, g.pos[i] >> 1);
}

__global__ void fanout_index(AigView graph, std::uint32_t* cursor, const std::uint32_t* begin,
                             FanoutEdge* fanouts) {
  const auto node = graph.first_and + detail::thread_index();
  if (node >= graph.node_count || graph.fanin0[node] == kLitInvalid) return;
  const auto a = graph.fanin0[node], b = graph.fanin1[node];
  const auto put = [&](Lit input, Lit sibling) {
    const auto id = lit_id(input);
    // Preserve the row length. All consumers skip rows over the scan
    // limit, so no edge data or scatter atomics are needed for them.
    const auto first = begin[id];
    if (begin[id + 1] - first > resub_detail::kMaxFanoutScan) return;
    const auto index = atomicAdd(cursor + id, 1u);
    fanouts[first + index] = FanoutEdge::make(node, input, sibling);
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
// Window, truth and literal arrays interleave logical lanes at each index.
struct WarpRows {
  static constexpr std::uint32_t kLanes = 32;
  std::uint8_t* rows;
  std::uint32_t lane;
  // This lane's first element in the warp's unate and factor lists.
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
  // After mffc() the removal mask replaces the cone reference counts.
  // Side divisors need only an ID and a truth table.
  static_assert(resub_detail::kMaxConeNodes + 1 <= resub_detail::kMaxDivisors);
  static constexpr std::uint32_t kDivisor = kRemaining;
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
    using List = WarpRows::Strided<std::uint16_t>;
    WarpRows store;
    __device__ explicit MatchArrays(WarpRows s) : store(s) {}
    __device__ std::uint64_t& truth(std::uint32_t i, std::uint32_t word) const {
      // Roots with different table widths may share these rows across warps.
      // Keep the lane as the innermost index for every width.
      return reinterpret_cast<std::uint64_t*>(store.rows + std::size_t{kTruth} * kLanes)
          [(std::size_t{i} * Words + word) * kLanes + store.lane];
    }
    __device__ std::uint8_t& divisor(std::uint32_t i) const {
      return store.list<std::uint8_t>(kDivisor)[i];
    }
    __device__ std::uint32_t& sample(std::uint32_t i) const {
      return store.list<std::uint32_t>(kSample)[i];
    }
    __device__ List unates(std::uint32_t phase) const {
      return {store.lists + phase * resub_detail::kMaxDivisors * kLanes};
    }
    __device__ List factors() const { return unates(2); }
  };
};
static_assert(WarpStore::kSlot % 8 == 0 && WarpStore::kId % 4 == 0);

// Each resident block holds one scratch slot. We need at most the smaller of
// the resident block limit and the largest grid for this set of roots.
struct ScratchSlots {
  std::uint32_t* rows;
  std::uint32_t* next;  // Separate work cursors for the screen and exact search.
  // Keep the lists off the thread stack. Rare device faults were observed when
  // passing pointers to frame-local lists through the search.
  std::uint32_t* lists;
  std::uint32_t warp_words;
  std::uint32_t list_words;  // per thread
  unsigned shift;  // log2 physical lanes per root for short one-lane searches
};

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
                                    std::uint32_t* pending_count, RootList list, WarpStore store,
                                    std::uint32_t index) {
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
  static_assert(kBlockSize % WarpStore::kLanes == 0 && WarpStore::kLanes % Lanes == 0);
  // Short lists spread over more warps while retaining dense scratch indices.
  // Only a single-lane search can have a nonzero shift, and it needs no refill.
  const unsigned shift = Lanes == 1 ? scratch.shift : 0;
  const auto tid = detail::thread_index();
  const auto thread = tid >> shift;
  if ((thread << shift) != tid) return;
  constexpr auto width = WarpStore::kLanes;
  auto* const lists = reinterpret_cast<std::uint16_t*>(
      scratch.lists + std::size_t{thread / width} * width * scratch.list_words);
  const auto lane = thread % width;
  auto* const rows = scratch.rows + std::size_t{thread / width} * scratch.warp_words;
  const WarpStore store{{reinterpret_cast<std::uint8_t*>(rows), lane,
                         scratch.list_words ? lists + lane : nullptr}};
  const auto roots = list.roots ? list.count : graph.node_count - graph.first_and;
  const auto end = Lanes > 1 ? pending_size : roots;
  constexpr auto batch = width / Lanes;
  for (;;) {
    auto index = thread;
    if (!shift) {
      // All lanes, including those outside a partial batch, rejoin at the shuffle.
      const auto start = lane == 0 ? atomicAdd(scratch.next + (Lanes > 1), batch) : 0u;
      const auto first = __shfl_sync(0xffffffffu, start, 0);
      if (first >= end) return;
      index = first + lane / Lanes;
    }
    evaluate_resub_root<MaxLeaves, Lanes, Screen, Odc>(
        graph, max_depth, options, capacity, count, candidates, pending, pending_size,
        pending_count, list, store, index);
    if (shift) return;
  }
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
  // Candidate, winner, pending and two independent warp work cursors.
  constexpr auto counter_bytes = 5 * sizeof(std::uint32_t);
  if (auto status = matches_.reserve(5); !status) return status;
  auto* count = matches_.data();
  auto* selected = count + 1;
  auto* pending_count = count + 2;
  if (auto status = detail::check(cudaMemsetAsync(count, 0, counter_bytes, stream),
                                  "initialize GPU resub counters"); !status)
    return status;
  if (!visited) {
    selected_view_ = {count, selected, nullptr, nullptr};
    return {};
  }

  const auto offsets = g.node_count + 1;
  const bool wide = options.max_leaves > 8;
  // Search (including any replay) finishes before selection needs its
  // claim tables. Borrow that buffer for the cursors, offsets and edges.
  constexpr auto edge_words = sizeof(FanoutEdge) / sizeof(std::uint32_t);
  static_assert(sizeof(FanoutEdge) == 2 * sizeof(std::uint32_t));
  const auto index_words = 2 * std::size_t{offsets} + 2 * std::size_t{ands} * edge_words;
  // Leave room for selection up to the initial candidate estimate.
  // Otherwise every nonempty search would free and regrow the same buffer.
  const auto estimated_slots = std::size_t{visited / 16 + 1};
  const auto claim_words = detail::claim_words(select_nodes, estimated_slots);
  const bool group = visited >= (1u << 19) && visited < detail::kSparseCandidateAnds;
  const auto search_words = index_words + (group ? visited : 0u);
  if (auto status = claims_.reserve_released(std::max(search_words, claim_words)); !status)
    return status;
  auto* cursor = claims_.data();
  auto* begin = cursor + offsets;
  auto* fanouts = reinterpret_cast<FanoutEdge*>(begin + offsets);
  detail::copy_live_fanout<<<blocks(g.node_count), kBlockSize, 0, stream>>>(
      g.fanin0, a.fanout, g.first_and, g.node_count, cursor);
  if (g.po_count) remove_outputs<<<blocks(g.po_count), kBlockSize, 0, stream>>>(g, cursor);
  if (auto status = detail::check(cudaGetLastError(), "prepare resub fanouts"); !status)
    return status;
  if (auto status = detail::check(cudaMemsetAsync(begin, 0, sizeof(*begin), stream),
                                  "start resub fanout offsets"); !status) return status;
  std::size_t scan_bytes = 0;
  const auto scan = [&](void* scratch) {
    return detail::check(cub::DeviceScan::InclusiveSum(scratch, scan_bytes, cursor, begin + 1,
                                                       g.node_count, stream), "scan resub fanouts");
  };
  if (auto status = scan(nullptr); !status) return status;
  constexpr auto word_bytes = sizeof(std::uint32_t);
  const auto scan_words = (scan_bytes + word_bytes - 1) / word_bytes;
  if (auto status = resub_scan_.reserve(scan_words); !status) return status;
  if (auto status = scan(resub_scan_.data()); !status) return status;
  if (auto status = detail::check(cudaMemsetAsync(cursor, 0, offsets * sizeof(*cursor), stream),
                                  "initialize GPU fanout cursors"); !status) return status;
  fanout_index<<<blocks(ands), kBlockSize, 0, stream>>>(g, cursor, begin, fanouts);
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
  // Keep the order beyond both the fanout index and the verification queue.
  // A capacity replay reads the same permutation before selection reuses it.
  RootList list{roots, root_count, found};
  if (group) {
    auto* order = claims_.data() + index_words;
    if (auto status = detail::group_roots(input, roots, visited, order, stream); !status)
      return status;
    list = {order, visited, found};
  }
  // One scratch slot per block the device can keep resident, for the kernel that fits most.
  int device = 0, processors = 0, resident = 0;
  if (auto status = detail::check(cudaGetDevice(&device), "cudaGetDevice"); !status) return status;
  if (auto status = detail::check(
          cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device),
          "cudaDeviceGetAttribute"); !status) return status;
  for (const auto kernel :
       {evaluate_resub_roots<8, 1, false, false>, evaluate_resub_roots<12, 1, true, false>,
        evaluate_resub_roots<12, 32, false, false>,
        evaluate_resub_roots<8, 1, false, true>, evaluate_resub_roots<12, 1, true, true>,
        evaluate_resub_roots<12, 16, false, true>}) {
    int fit = 0;
    if (auto status = detail::check(
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit, kernel, kBlockSize, 0),
            "cudaOccupancyMaxActiveBlocksPerMultiprocessor"); !status) return status;
    resident = std::max(resident, fit);
  }
  // Warps can revisit a slot even if every screened root needs verification.
  // Cap both grids by the first pass. For the largest two-gate truth tables,
  // leaving one block per SM unused reduces cache pressure and scratch.
  if (options.max_leaves > 10 && options.max_new_nodes == 2 && resident > 1) --resident;
  const auto block_cap = std::size_t(processors) * resident;
  const auto slots = std::min<std::size_t>(blocks(visited), block_cap);
  if (slots == 0) return std::unexpected("GPU resub kernels do not fit the device");
  const auto warp_words = WarpStore::warp_words(options.max_leaves, options.max_new_nodes);
  const auto slot_words = (kBlockSize / WarpStore::kLanes) * warp_words;
  // Each logical warp keeps its lists after the window rows.
  // N=0 never enumerates pairs, N=1 reuses one list across phases, and
  // N=2 needs both unate lists plus the inner factors.
  constexpr std::uint32_t words_per_list =
      resub_detail::kMaxDivisors * sizeof(std::uint16_t) / word_bytes;
  static_assert(resub_detail::kMaxDivisors % 2 == 0);
  const auto list_count = options.max_new_nodes == 2 ? 3u : options.max_new_nodes;
  const auto per_thread = list_count * words_per_list;
  const auto list_words = std::size_t{kBlockSize} * per_thread;
  if (auto status = kernel_scratch_.reserve_released(slots * (slot_words + list_words));
      !status)
    return status;
  auto* const lists = kernel_scratch_.data() + slots * slot_words;
  unsigned shift = 0;
  // For a short first pass or follow-up, expose more than two waves of
  // blocks so long searches do not hold up an entire warp of roots.
  if (slots < block_cap) {
    while (shift < 5 && (slots << shift) <= 2 * block_cap) ++shift;
  }
  const ScratchSlots scratch{kernel_scratch_.data(), pending_count + 1, lists, warp_words,
                             per_thread, shift};
  const auto grid = static_cast<std::uint32_t>(slots);
  const auto evaluate_with = [&]<bool Odc>(std::uint32_t capacity) -> Status {
    if (auto status = results_.reserve_released(std::size_t{capacity} * candidate_words); !status)
      return status;
    auto* candidates = reinterpret_cast<ResubCandidate*>(results_.data());
    if (!wide) {
      evaluate_resub_roots<8, 1, false, Odc><<<grid << shift, kBlockSize, 0, stream>>>(
          input, max_depth, options, capacity, count, candidates, nullptr, 0, nullptr, list,
          scratch);
      return detail::check(cudaGetLastError(), "evaluate_resub_roots");
    }
    evaluate_resub_roots<12, 1, true, Odc><<<grid << shift, kBlockSize, 0, stream>>>(
        input, max_depth, options, capacity, count, candidates, pending, 0, pending_count, list,
        scratch);
    if (auto status = detail::check(cudaGetLastError(), "screen resub roots"); !status) return status;
    std::uint32_t survivors = 0;
    if (auto status = detail::copy_and_wait(&survivors, pending_count, sizeof(survivors),
                                           cudaMemcpyDeviceToHost, stream); !status) return status;
    if (survivors == 0) return {};
    // A full warp checks one root, or two when the ODC window adds
    // work that is replicated across the lanes of each group.
    constexpr auto lanes = Odc ? 16u : 32u;
    constexpr auto roots_per_block = kBlockSize / lanes;
    const auto needed = survivors / roots_per_block + (survivors % roots_per_block != 0);
    const auto exact_grid = std::min(grid, needed);
    evaluate_resub_roots<12, lanes, false, Odc><<<exact_grid, kBlockSize, 0, stream>>>(
        input, max_depth, options, capacity, count, candidates, pending, survivors, nullptr,
        list, scratch);
    return detail::check(cudaGetLastError(), "verify wide resub roots");
  };
  const auto evaluate = [&](std::uint32_t capacity) {
    return options.odc_levels != 0 ? evaluate_with.template operator()<true>(capacity)
                                   : evaluate_with.template operator()<false>(capacity);
  };
  // These bounds size scratch only. Replay the same snapshot if more roots
  // qualify than fit, before selecting any replacement.
  const auto existing_slots = results_.bytes() / sizeof(ResubCandidate);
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
    // Replay both stages from their first root.
    if (auto status = detail::check(cudaMemsetAsync(count, 0, counter_bytes, stream),
                                    "reset GPU resub counters"); !status) return status;
    if (auto status = evaluate(candidates); !status) return status;
  }
  auto* records = reinterpret_cast<ResubCandidate*>(results_.data());
  if (follow_up) {
    return detail::choose_candidates(select_nodes, candidates, records, count, selected, claims_,
                                     selected_, false, selected_view_, nullptr, true, true);
  }
  return detail::choose_candidates(select_nodes, candidates, records, count, selected, claims_,
                                   selected_, true, selected_view_, stream, true);
}

}  // namespace aig::gpu
