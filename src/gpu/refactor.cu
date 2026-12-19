#include "gpu/evaluate.hpp"

#include <algorithm>
#include <cassert>
#include <string>
#include <type_traits>
#include <vector>

#include "choose.cuh"
#include "hash.cuh"
#include "refactor/window.hpp"
#include "root_order.cuh"

namespace aig::gpu {
namespace {

using refactor_detail::Packed;
using refactor_detail::PackedReplacement;
using refactor_detail::Strided;
using refactor_detail::View;

constexpr unsigned kLocalAndCapacity = std::extent_v<decltype(ReplacementRecord::ands)> / 2;
// Every retained local AND reaches the output, so L ANDs have at most L + 1
// old fanins. The replacement can also protect the original cut leaves.
struct RefactorCandidate : detail::SelectionCandidate<std::extent_v<decltype(Packed::own)>,
                                                       std::extent_v<decltype(Packed::prot)>> {
  static constexpr bool kTimingPriority = true;
};
// sixteen, twenty, and twentythree never exceed 16 own nodes or 14 protected
// nodes. Keep that measured bound instead of the window maximum.
constexpr unsigned kSparseList = 16;
// Truth tables of up to ten leaves need 16 words. The 12-leaf kernel needs about 2.6 KiB
// more scratch per launched thread.
constexpr unsigned kSmallLeaves = 10;
constexpr unsigned kSmallWords = 1u << (kSmallLeaves - 6);


struct RefactorClaim {
  static constexpr bool kTimingPriority = true;
  static constexpr bool kDeferRecords = true;
  struct MatchOnly { Match match; } replacement;
  std::uint32_t own_count = 0, prot_count = 0;
  NodeId own[kSparseList]{};
  NodeId prot[kSparseList]{};
};


constexpr unsigned kPartitionStack = 192;
constexpr std::uint32_t kManyRefs = 0xffff;
constexpr std::uint32_t kPartitionMinAnds = 10u << 20;

// Claim a node as a partition root once; returns true for the first claimer.
__device__ bool claim_root(std::uint32_t* claimed, NodeId id) {
  const auto bit = 1u << (id & 31);
  return (atomicOr(claimed + (id >> 5), bit) & bit) == 0;
}

// One level of the disjoint MFFC partition: find each frontier root's reconvergence-driven cut
// over its own MFFC, mark it as a root to evaluate when the cone has two or more nodes, and
// push the unclaimed AND leaves as the next frontier.
__global__ void partition_level(View g, unsigned max_leaves, const std::uint32_t* frontier,
                                std::uint32_t n, std::uint32_t* claimed, std::uint8_t* mask,
                                const std::uint8_t* active, std::uint32_t* next,
                                std::uint32_t* next_count, std::uint32_t next_capacity) {
  const auto t = detail::thread_index();
  if (t >= n) return;
  const NodeId root = frontier[t];
  NodeId ids[kPartitionStack];
  // A cone makes fewer than 2 * kPartitionStack references, so a count clamped above that
  // reaches zero exactly when the full count does. The narrow type keeps this frame below
  // the one the rewrite kernels already reserve, so the stack reservation does not grow.
  std::uint16_t refs[kPartitionStack];
  static_assert(2 * kPartitionStack < kManyRefs);
  const auto other_refs = [&](NodeId id) {
    const auto count = g.fanout[id] - 1;
    return static_cast<std::uint16_t>(count < kManyRefs ? count : kManyRefs);
  };
  // A leaf already has an entry in ids and refs. Keep its index so looking
  // up a reference count does not scan the cone on every expansion.
  static_assert(kPartitionStack <= 256);
  std::uint8_t cut[refactor_detail::kMaxLeaves];
  unsigned size = 0, leaves = 0, cone = 1;
  const auto visit = [&](NodeId id) -> int {
    for (unsigned j = 0; j < size; ++j) if (ids[j] == id) return int(j);
    return -1;
  };
  ids[size] = root; refs[size++] = 0;
  for (const NodeId id : {g.fanin0[root] >> 1, g.fanin1[root] >> 1}) {
    const int at = visit(id);
    if (at >= 0) { --refs[at]; continue; }
    ids[size] = id; refs[size++] = other_refs(id);
    cut[leaves++] = static_cast<std::uint8_t>(size - 1);
  }
  for (;;) {
    unsigned best = leaves, cost = 3; NodeId best_id = 0;
    for (unsigned i = 0; i < leaves; ++i) {
      const NodeId id = ids[cut[i]];
      if (id < g.first_and || refs[cut[i]] != 0) continue;
      unsigned extra = 0;
      for (const NodeId f : {g.fanin0[id] >> 1, g.fanin1[id] >> 1}) extra += visit(f) < 0;
      if (extra < cost || (extra == cost && g.level[id] > g.level[best_id])) {
        cost = extra; best = i; best_id = id;
      }
      if (cost == 0) break;
    }
    if (best == leaves || leaves - 1 + cost > max_leaves || size + cost > kPartitionStack) break;
    cut[best] = cut[--leaves];
    for (const NodeId f : {g.fanin0[best_id] >> 1, g.fanin1[best_id] >> 1}) {
      const int at = visit(f);
      if (at >= 0) { --refs[at]; continue; }
      ids[size] = f; refs[size++] = other_refs(f);
      cut[leaves++] = static_cast<std::uint8_t>(size - 1);
    }
    ++cone;
  }
  mask[root] = cone >= 2 && (!active || active[root]);
  for (unsigned i = 0; i < leaves; ++i) {
    const NodeId id = ids[cut[i]];
    if (id < g.first_and || !claim_root(claimed, id)) continue;
    const auto slot = atomicAdd(next_count, 1u);
    if (slot < next_capacity) next[slot] = id;  // overflow is detected from the count
  }
}

__global__ void seed_po_frontier(View g, const Lit* pos, std::uint32_t count, std::uint32_t* claimed,
                                 std::uint32_t* frontier, std::uint32_t* frontier_count,
                                 std::uint32_t capacity) {
  const auto i = detail::thread_index();
  if (i >= count) return;
  const NodeId id = pos[i] >> 1;
  if (id < g.first_and || !claim_root(claimed, id)) return;
  const auto slot = atomicAdd(frontier_count, 1u);
  if (slot < capacity) frontier[slot] = id;
}

// What one thread keeps while it evaluates a root. Each thread walks its share of the roots,
// so a kernel needs one per launched thread.
template <class Evaluation, unsigned Words, bool Dc = false>
struct RootScratch {
  Evaluation packed;
  refactor_detail::Workspace<Evaluation::kCapacity, Words, Dc> workspace;
};

// The device buffer holds one RootScratch per thread, but interleaves the scratch of the
// lanes of a warp the way the frame (local memory) does: element i of an array of T at byte
// offset `offset` of a RootScratch lies at offset * 32 + (i * 32 + lane) * sizeof(T) of its
// warp's block. The lanes' accesses to the same element then share cache lines, where one
// RootScratch per thread would give each lane its own line. Buffers hold whole warps.
constexpr unsigned kLanes = 32;
std::size_t scratch_slots(std::uint32_t threads) {
  return (std::size_t{threads} + kLanes - 1) / kLanes * kLanes;
}

template <class Evaluation, unsigned Words>
struct InterleavedScratch {
  using Scratch = RootScratch<Evaluation, Words, false>;
  refactor_detail::ReplacementView<Evaluation::kCapacity, kLanes> packed;
  refactor_detail::WorkspaceView<Evaluation::kCapacity, Words, kLanes> workspace;

  __device__ void bind(Scratch* buffer, std::uint32_t thread) {
    auto* const warp = reinterpret_cast<char*>(buffer + thread / kLanes * kLanes);
    const unsigned lane = thread % kLanes;
    // Only the addresses of the fields of the first RootScratch are used, as their offsets.
    auto& first = *reinterpret_cast<Scratch*>(warp);
    const auto at = [&]<class T>(T* field) {
      const auto offset = static_cast<std::size_t>(reinterpret_cast<char*>(field) - warp);
      return Strided<T, kLanes>{
          reinterpret_cast<T*>(warp + offset * kLanes + lane * sizeof(T))};
    };
    packed.own = at(first.packed.own);
    packed.prot = at(first.packed.prot);
    packed.ands = at(first.packed.ands);
    auto& ws = first.workspace;
    auto& view = workspace;
    view.trial.own = at(ws.trial.own);
    view.trial.prot = at(ws.trial.prot);
    view.trial.ands = at(ws.trial.ands);
    view.value = at(ws.value);
    view.truth = at(ws.truth);
    view.base = at(ws.base);
    view.factor.cover.cubes = at(ws.factor.cover.cubes);
    view.factor.cubes = at(ws.factor.cubes);
    view.factor.joins = at(ws.factor.joins);
    view.factor.inverse = at(ws.factor.inverse);
    view.factor.result = at(ws.factor.result);
    view.factor.words = at(ws.factor.words);
    view.levels = at(ws.levels);
    view.remap = at(ws.remap);
  }
};

// Where a thread's scratch lives. The CUDA runtime reserves the largest kernel frame for every
// thread the device can hold, so a kernel normally takes slot `thread` of a device buffer,
// which follows the threads launched. When an earlier kernel (resub) already made the runtime
// reserve enough stack, the frame costs nothing more and the buffer would only add to it.
// The don't-care scratch keeps one RootScratch per thread.
template <class Scratch, bool InFrame>
struct ScratchSlot {
  __device__ Scratch& get(Scratch* buffer, std::uint32_t thread) { return buffer[thread]; }
};
template <class Evaluation, unsigned Words>
struct ScratchSlot<RootScratch<Evaluation, Words, false>, false> {
  InterleavedScratch<Evaluation, Words> view;
  __device__ auto& get(RootScratch<Evaluation, Words, false>* buffer, std::uint32_t thread) {
    view.bind(buffer, thread);
    return view;
  }
};
template <class Scratch>
struct ScratchSlot<Scratch, true> {
  Scratch local;
  __device__ Scratch& get(Scratch*, std::uint32_t) { return local; }
};
// Frame of a root kernel without its scratch, from cuobjdump --dump-resource-usage. If this
// falls behind the kernels, the runtime grows its reservation instead.
constexpr std::size_t kRootFrameBytes = 1168;

template <unsigned Words, bool InFrame, bool Dc>
__global__ void rebuild_refactor_winners(View graph, detail::HashView hash, unsigned max_leaves,
                                         std::uint32_t max_depth, bool zero_gain,
                                         unsigned first_cut_leaves, bool mffc_cut, const RefactorClaim* claims,
                                         const std::uint32_t* slots, std::uint32_t winners,
                                         ReplacementRecord* records,
                                         RootScratch<PackedReplacement<kLocalAndCapacity>, Words, Dc>* scratch,
                                         std::uint32_t threads) {
  const auto thread = detail::thread_index();
  if (thread >= threads) return;
  ScratchSlot<RootScratch<PackedReplacement<kLocalAndCapacity>, Words, Dc>, InFrame> slot;
  auto& [packed, workspace] = slot.get(scratch, thread);
  const auto lookup = [&](Lit a, Lit b) { return hash.find(a, b); };
  for (std::uint64_t i = thread; i < winners; i += threads) {
    const auto& claim = claims[slots[i]];
    auto& replacement = records[i];
    if (!refactor_detail::evaluate_root(
            graph, claim.replacement.match.root, max_leaves, max_depth, zero_gain, kLocalAndCapacity,
            lookup, packed, workspace, first_cut_leaves, mffc_cut)) {
      replacement = {};
      replacement.match = claim.replacement.match;
      replacement.match.gain = -0x7fffffff;
      replacement.and_count = 0;
      continue;
    }
    replacement.match = claim.replacement.match;
    replacement.output = packed.output;
    replacement.and_count = packed.n_local;
    for (unsigned n = 0; n < packed.n_local && n < kLocalAndCapacity; ++n) {
      replacement.ands[2 * n] = packed.ands[n][0];
      replacement.ands[2 * n + 1] = packed.ands[n][1];
    }
  }
}

// Spread short follow-up lists over more warps, up to one warp per root.
// Limit the launch to four times the scratch thread cap. At or above the
// cap keep all lanes for the full-warp shuffle in next_batch().
unsigned followup_shift(unsigned roots, unsigned cap) {
  if (roots >= cap) return 0;
  unsigned shift = 0;
  while (shift < 5 && (roots << shift) <= 2 * cap) ++shift;
  return shift;
}

template <unsigned Words, class Evaluation, bool InFrame, bool Dc, class Candidate>
__global__ void evaluate_refactor_roots(View graph, detail::HashView hash, unsigned max_leaves,
                                       std::uint32_t max_depth, bool zero_gain,
                                       unsigned first_cut_leaves, bool mffc_cut, std::uint32_t capacity,
                                       std::uint32_t* count, Candidate* candidates,
                                       const std::uint8_t* active,
                                       RootScratch<Evaluation, Words, Dc>* scratch,
                                       std::uint32_t threads, std::uint8_t* found = nullptr,
                                       const NodeId* list = nullptr, std::uint32_t listed = 0,
                                       NodeId* overflow = nullptr, unsigned shift = 0) {
  // Only one lane per group evaluates a root. The dense thread index
  // keeps scratch per root, regardless of how many physical lanes launch.
  const auto tid = detail::thread_index();
  const auto thread = tid >> shift;
  if ((thread << shift) != tid || thread >= threads) return;
  ScratchSlot<RootScratch<Evaluation, Words, Dc>, InFrame> slot;
  auto& [packed, workspace] = slot.get(scratch, thread);
  const auto lookup = [&](Lit a, Lit b) { return hash.find(a, b); };
  constexpr auto own_capacity = std::extent_v<decltype(Candidate::own)>;
  constexpr auto prot_capacity = std::extent_v<decltype(Candidate::prot)>;
  const auto roots = list ? listed : graph.num_nodes - graph.first_and;
  // Each warp starts with its own roots and takes another batch as soon as
  // it finishes, so a few expensive covers cannot hold up a whole stride.
  // When roots need multiple batches the scratch cap is a block multiple.
  constexpr unsigned width = 32;
  static_assert(detail::kBlockSize % width == 0);
  const auto lane = thread % width;
  const auto next_batch = [&]() {
    if (threads >= roots) return roots;
    const auto first = lane == 0 ? atomicAdd(count + 2, width) : 0u;
    return threads + __shfl_sync(0xffffffffu, first, 0);
  };
  for (auto first = thread - lane; first < roots; first = next_batch()) {
    const auto index = first + lane;
    if (index >= roots) continue;
    const auto root = list ? list[index] : graph.first_and + index;
    if (active && !active[root]) continue;
    if (!refactor_detail::evaluate_root(graph, root, max_leaves, max_depth, zero_gain,
                                        kLocalAndCapacity, lookup, packed, workspace,
                                        first_cut_leaves, mffc_cut)) continue;
    if (packed.n_local > kLocalAndCapacity) continue;
    if (packed.n_own > own_capacity || packed.n_prot > prot_capacity) continue;

    const auto slot = atomicAdd(count, 1u);
    if (found && packed.gain > 0) found[root] = 1;
    if (slot >= capacity) {
      // The caller grows the records to the reported count and evaluates only these roots.
      if (overflow) overflow[slot - capacity] = root;
      continue;
    }
    auto& candidate = candidates[slot];
    // Refactor uses the otherwise spare cut slot to mark depth-reducing zero-gain candidates.
    candidate.replacement.match = {root, static_cast<std::int32_t>(packed.gain), packed.new_level,
                                   packed.timing, 0};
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
}

// The stack the CUDA runtime already reserves for every thread the device can hold.
std::size_t reserved_stack() {
  std::size_t limit = 1024;
  // An advisory query must not fail a later launch check.
  if (cudaDeviceGetLimit(&limit, cudaLimitStackSize) != cudaSuccess) cudaGetLastError();
  return limit;
}


struct DeviceBuffers {
  std::vector<void*> ptrs;
  cudaStream_t stream;
  cudaError_t allocation_error = cudaSuccess;

  explicit DeviceBuffers(cudaStream_t s) : stream(s) {}
  DeviceBuffers(const DeviceBuffers&) = delete;
  DeviceBuffers& operator=(const DeviceBuffers&) = delete;
  ~DeviceBuffers() {
    if (ptrs.empty()) return;
    cudaStreamSynchronize(stream);
    for (auto* p : ptrs) cudaFreeAsync(p, stream);
  }
  template <class T> T* alloc(std::size_t n) {
    void* p = nullptr;
    if (allocation_error != cudaSuccess) return nullptr;
    allocation_error = cudaMallocAsync(&p, n * sizeof(T), stream);
    if (allocation_error != cudaSuccess) return nullptr;
    ptrs.push_back(p);
    return static_cast<T*>(p);
  }
};

__global__ void count_partition_roots(const std::uint8_t* mask, NodeId nodes,
                                      std::uint32_t* count) {
  const auto node = detail::thread_index();
  const auto marked = __syncthreads_count(node < nodes && mask[node]);
  if (threadIdx.x == 0 && marked) atomicAdd(count, static_cast<std::uint32_t>(marked));
}

// Mark the roots to evaluate: every node whose MFFC cut is not inside another root's cut,
// starting from the primary outputs. Each AND can be claimed once, so all frontiers
// fit consecutively in one queue with one entry per AND.
Status partition_roots(const View& view, const AigView& graph, unsigned max_leaves,
                       const std::uint8_t* active, std::uint8_t* mask,
                       cudaStream_t stream, std::uint32_t* mask_roots) {
  // Only the root mask survives into evaluation and selection.
  DeviceBuffers buffers{stream};
  const auto nodes = view.num_nodes;
  const std::uint32_t capacity = nodes - view.first_and;
  auto* claimed = buffers.alloc<std::uint32_t>(nodes / 32 + 1);
  auto* queue = buffers.alloc<std::uint32_t>(capacity);
  auto* counts = buffers.alloc<std::uint32_t>(2);
  if (!counts) return detail::check(buffers.allocation_error, "allocate GPU refactor partition");
  cudaMemsetAsync(claimed, 0, (nodes / 32 + 1) * sizeof(std::uint32_t), stream);
  cudaMemsetAsync(mask, 0, nodes, stream);
  cudaMemsetAsync(counts, 0, 2 * sizeof(std::uint32_t), stream);
  seed_po_frontier<<<detail::blocks(graph.po_count), detail::kBlockSize, 0, stream>>>(
      view, graph.pos, graph.po_count, claimed, queue, counts, capacity);
  if (auto status = detail::check(cudaGetLastError(), "seed_po_frontier"); !status) return status;
  std::uint32_t n = 0, head = 0;
  for (;;) {
    if (auto status = detail::copy_and_wait(&n, counts, sizeof(n), cudaMemcpyDeviceToHost, stream);
        !status) return status;
    if (n > capacity - head) return std::unexpected("GPU refactor partition claimed a root twice");
    if (n == 0) break;
    cudaMemsetAsync(counts, 0, sizeof(std::uint32_t), stream);
    partition_level<<<detail::blocks(n), detail::kBlockSize, 0, stream>>>(
        view, max_leaves, queue + head, n, claimed, mask, active, queue + head + n, counts,
        capacity - head - n);
    if (auto status = detail::check(cudaGetLastError(), "partition_level"); !status) return status;
    head += n;
  }

  // Learned capacity needs no mask count. The second counter was zeroed at seed time.
  if (!mask_roots) return {};
  count_partition_roots<<<detail::blocks(nodes), detail::kBlockSize, 0, stream>>>(
      mask, nodes, counts + 1);
  if (auto status = detail::check(cudaGetLastError(), "count GPU refactor partition roots");
      !status) return status;
  return detail::copy_and_wait(mask_roots, counts + 1, sizeof(*mask_roots),
                               cudaMemcpyDeviceToHost, stream);
}

// Only the counted prefixes are initialized. Copy them when growing the
// buffer and restart the warp cursor for the remaining roots.
template <class Candidate>
__global__ void grow_refactor_candidates(const Candidate* from, Candidate* to,
                                         std::uint32_t capacity, std::uint32_t* count) {
  const auto i = detail::thread_index();
  if (i == 0) {
    count[0] = capacity;
    count[2] = 0;
  }
  if (i >= capacity) return;
  const auto& src = from[i];
  auto& dst = to[i];
  dst.replacement.match = src.replacement.match;
  if constexpr (!Candidate::kDeferRecords) {
    dst.replacement.output = src.replacement.output;
    dst.replacement.and_count = src.replacement.and_count;
    for (unsigned j = 0; j < 2 * src.replacement.and_count; ++j)
      dst.replacement.ands[j] = src.replacement.ands[j];
  }
  dst.own_count = src.own_count;
  dst.prot_count = src.prot_count;
  for (unsigned j = 0; j < src.own_count; ++j) dst.own[j] = src.own[j];
  for (unsigned j = 0; j < src.prot_count; ++j) dst.prot[j] = src.prot[j];
}

// Collects candidate records into `results` without knowing their number in advance. The
// first evaluation keeps the first `capacity` records and lists the roots of the rest after
// them; when it overflows, the records grow to the exact count and only the listed roots are
// evaluated again. Evaluation is deterministic, so the records are those one evaluation with
// room for all would give. `evaluate(records, capacity, list, listed, overflow)` launches the
// root kernel over the listed roots, or over all of them when `list` is null.
template <class Candidate, class Evaluate>
Status collect_candidates(detail::WordBuffer& results, std::uint32_t roots, std::uint32_t capacity,
                          bool speculative, std::uint32_t* count, cudaStream_t stream,
                          std::uint32_t& size, Evaluate&& evaluate) {
  static_assert(sizeof(Candidate) % sizeof(std::uint32_t) == 0);
  constexpr auto candidate_words = sizeof(Candidate) / sizeof(std::uint32_t);
  capacity = std::min(capacity, roots);
  for (;;) {
    const auto record_words = std::size_t{capacity} * candidate_words;
    const auto status = [&]() -> Status {
      if (auto reserved = results.reserve_released(record_words + (roots - capacity)); !reserved)
        return reserved;
      return evaluate(reinterpret_cast<Candidate*>(results.data()), capacity, nullptr, 0,
                      results.data() + record_words);
    }();
    if (!status) {
      // The exact allocation can fit even if the first guess does not.
      if (!speculative || capacity == 0 ||
          status.error().find(cudaGetErrorString(cudaErrorMemoryAllocation)) == std::string::npos)
        return status;
      cudaGetLastError();
      capacity = 0;
      continue;
    }
    break;
  }
  if (auto status = detail::copy_and_wait(&size, count, sizeof(size), cudaMemcpyDeviceToHost,
                                          stream);
      !status) return status;
  if (size <= capacity) return {};
  detail::WordBuffer grown;
  if (auto status = grown.reserve(std::size_t{size} * candidate_words); !status) return status;
  const auto record_words = std::size_t{capacity} * candidate_words;
  grow_refactor_candidates<<<detail::blocks(std::max(1u, capacity)), detail::kBlockSize, 0, stream>>>(
      reinterpret_cast<const Candidate*>(results.data()), reinterpret_cast<Candidate*>(grown.data()),
      capacity, count);
  if (auto status = detail::check(cudaGetLastError(), "grow GPU refactor candidates"); !status)
    return status;
  if (auto status = evaluate(reinterpret_cast<Candidate*>(grown.data()), size,
                             results.data() + record_words, size - capacity, nullptr);
      !status) return status;
  std::uint32_t again = 0;
  if (auto status = detail::copy_and_wait(&again, count, sizeof(again), cudaMemcpyDeviceToHost,
                                          stream);
      !status) return status;
  if (again != size) return std::unexpected("GPU refactor overflow evaluation changed its candidates");
  // The old records and list are freed once the device is done with them.
  results.swap(grown);
  return {};
}

}  // namespace

Status CandidateEvaluator::run_refactor_device(const DeviceAig& graph, const DeviceAnalysis& timing,
                                                std::uint32_t max_depth, unsigned max_leaves,
                                                bool zero_gain, cudaStream_t stream,
                                                const std::uint8_t* active, std::uint8_t* found) {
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

  const auto stack = reserved_stack();
  if (auto status = matches_.reserve(3); !status) return status;
  auto* count = matches_.data();
  auto* selected = count + 1;
  if (auto status = detail::check(cudaMemsetAsync(count, 0, 3 * sizeof(*count), stream),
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
  View view{g.fanin0, g.fanin1, a.fanout, a.level, a.rev_level, g.first_and, g.node_count};
  view.dc_support = refactor_dc_support_;
  // The smaller first cut exposes more factoring opportunities in wide, shallow graphs.
  const unsigned first_cut_leaves =
      graph.depth() <= 32 && ands >= 8192 ? 5 : kRefactorFirstCutLeaves;
  // Large graphs only evaluate the roots of a disjoint MFFC partition built from the outputs
  // (as CULS does), cut with the MFFC-only cut; smaller graphs keep the full scan.
  auto& seen = refactor_density_[zero_gain ? 1 : 0];
  const bool similar = seen.per_2_20 != 0 && seen.leaves == max_leaves &&
                       std::uint64_t{ands} * 2 >= seen.ands &&
                       std::uint64_t{seen.ands} * 2 >= ands;
  bool mffc_cut = false;
  std::uint32_t mask_roots = 0;
  DeviceBuffers partition_buffers{stream};
  if (ands >= kPartitionMinAnds) {
    auto* mask = partition_buffers.alloc<std::uint8_t>(g.node_count);
    if (!mask) return detail::check(partition_buffers.allocation_error, "allocate GPU refactor root mask");
    if (auto status = partition_roots(view, g, max_leaves, active, mask, stream,
                                      similar ? nullptr : &mask_roots);
        !status) return status;
    mffc_cut = true;
    active = mask;
  }
  // Return how many threads to launch and where their scratch goes: a null buffer means the
  // stack the device reserved before this pass already holds it.
  const auto reserve_scratch = [&]<class Scratch>(std::uint32_t work, Scratch*& scratch,
                                                  std::uint32_t& threads) -> Status {
    static_assert(sizeof(Scratch) % sizeof(std::uint32_t) == 0);
    if (auto status = detail::scratch_thread_cap(scratch_threads_); !status) return status;
    threads = std::min(work, scratch_threads_);
    if (stack >= sizeof(Scratch) + kRootFrameBytes) {
      scratch = nullptr;
      return kernel_scratch_.discard();
    }
    if (auto status = kernel_scratch_.reserve_released(
            scratch_slots(threads) * (sizeof(Scratch) / sizeof(std::uint32_t)));
        !status) return status;
    scratch = reinterpret_cast<Scratch*>(kernel_scratch_.data());
    return {};
  };
  // Group only full scans with enough work to amortize the extra launch.
  // Selection reuses this buffer after the last candidate has been evaluated.
  NodeId* order = nullptr;
  if (ands >= 65536 && ands < detail::kSparseCandidateAnds) {
    if (auto status = claims_.reserve_released(ands); !status) return status;
    order = claims_.data();
    if (auto status = detail::group_roots(view, nullptr, ands, order, stream); !status)
      return status;
  }
  const auto collect = [&]<class Candidate, bool Sparse>() -> Status {
    using Evaluation = std::conditional_t<Sparse, PackedReplacement<kLocalAndCapacity>, Packed>;
    const auto evaluate = [&](Candidate* records, std::uint32_t capacity, const NodeId* list,
                              std::uint32_t listed, NodeId* overflow) -> Status {
      const auto launch = [&]<unsigned Words, bool Dc>() -> Status {
        RootScratch<Evaluation, Words, Dc>* scratch = nullptr;
        std::uint32_t threads = 0;
        if (auto status = reserve_scratch(list ? listed : ands, scratch, threads); !status)
          return status;
        const auto run = [&]<bool InFrame>() {
          evaluate_refactor_roots<Words, Evaluation, InFrame, Dc>
              <<<detail::blocks(threads), detail::kBlockSize, 0, stream>>>(
                  view, hash, max_leaves, max_depth, zero_gain, first_cut_leaves, mffc_cut,
                  capacity, count, records, active, scratch, threads, found,
                  list ? list : order, list ? listed : ands, overflow);
        };
        if (scratch) run.template operator()<false>();
        else run.template operator()<true>();
        return detail::check(cudaGetLastError(), "evaluate_refactor_roots");
      };
      const auto sized = [&]<bool Dc>() -> Status {
        if (max_leaves <= kSmallLeaves) return launch.template operator()<kSmallWords, Dc>();
        return launch.template operator()<refactor_detail::kMaxWords, Dc>();
      };
      return view.dc_support ? sized.template operator()<true>() : sized.template operator()<false>();
    };
    // Each root contributes at most one record. The first guess is a fraction of the roots:
    // on the benchmark graphs 4-37% of them hold a positive-gain candidate and 42-47% a
    // zero-gain one. A similar earlier pass sizes it by its density instead. A guess that is
    // too small costs the evaluation of the roots past it once more.
    const std::uint32_t roots = mffc_cut && !similar ? mask_roots : ands;
    // The compact claims keep their earlier guesses: every masked root, or a 32nd of them.
    const unsigned fraction = Sparse ? (zero_gain ? 1 : 32) : (zero_gain ? 2 : 4);
    std::uint64_t estimate = (std::uint64_t{roots} + fraction - 1) / fraction;
    if (similar) estimate = (((std::uint64_t{ands} * seen.per_2_20) >> 20) * 5 / 4) + 1024;
    // Keep the existing speculative allocation limit of the claim records.
    if constexpr (Sparse) estimate = std::min(estimate, std::uint64_t{ands} * 9 / 16);
    std::uint32_t size = 0;
    if (auto status = collect_candidates<Candidate>(
            results_, ands, static_cast<std::uint32_t>(std::min<std::uint64_t>(estimate, ands)),
            true, count, stream, size, evaluate);
        !status) return status;
    seen = {(std::uint64_t{size} << 20) / ands + 1, ands, max_leaves};
    if (!size) {
      selected_view_ = {count, selected, nullptr, nullptr};
      return {};
    }
    const auto* candidates = reinterpret_cast<const Candidate*>(results_.data());
    return detail::choose_candidates(g.node_count, size, candidates, count, selected, claims_,
                                     selected_, true, selected_view_, stream, Sparse || order != nullptr);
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
  if (auto status = detail::check(
          cudaMallocAsync(&saved, (nodes + winners) * sizeof(*saved), stream), "cudaMalloc");
      !status) return status;
  if (auto status = detail::copy_and_wait(saved, selected_.data(), (nodes + winners) * sizeof(*saved),
                                          cudaMemcpyDeviceToDevice, stream);
      !status) {
    cudaFreeAsync(saved, stream);
    return status;
  }
  const auto record_words = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
  if (auto status = claims_.discard(); !status) {
    cudaFreeAsync(saved, stream);
    return status;
  }
  if (auto status = selected_.reserve_released(nodes + std::size_t{winners} * record_words);
      !status) {
    cudaFreeAsync(saved, stream);
    return status;
  }
  if (auto status = detail::copy_and_wait(selected_.data(), saved, nodes * sizeof(*saved),
                                          cudaMemcpyDeviceToDevice, stream);
      !status) {
    cudaFreeAsync(saved, stream);
    return status;
  }
  auto* records = reinterpret_cast<ReplacementRecord*>(selected_.data() + nodes);
  const auto rebuild = [&]<unsigned Words, bool Dc>() -> Status {
    RootScratch<PackedReplacement<kLocalAndCapacity>, Words, Dc>* scratch = nullptr;
    std::uint32_t threads = 0;
    if (auto status = reserve_scratch(winners, scratch, threads); !status) return status;
    const auto run = [&]<bool InFrame>() {
      rebuild_refactor_winners<Words, InFrame, Dc>
          <<<detail::blocks(threads), detail::kBlockSize, 0, stream>>>(
              view, hash, max_leaves, max_depth, zero_gain, first_cut_leaves, mffc_cut,
              reinterpret_cast<const RefactorClaim*>(results_.data()), saved + nodes, winners,
              records, scratch, threads);
    };
    if (scratch) run.template operator()<false>();
    else run.template operator()<true>();
    return detail::check(cudaGetLastError(), "rebuild_refactor_winners");
  };
  const auto rebuild_sized = [&]<bool Dc>() -> Status {
    return max_leaves <= kSmallLeaves ? rebuild.template operator()<kSmallWords, Dc>()
                                      : rebuild.template operator()<refactor_detail::kMaxWords, Dc>();
  };
  if (auto status = view.dc_support ? rebuild_sized.template operator()<true>()
                                    : rebuild_sized.template operator()<false>();
      !status) {
    cudaFreeAsync(saved, stream);
    return status;
  }
  if (auto status = detail::check(cudaFreeAsync(saved, stream), "cudaFree"); !status)
    return status;
  selected_view_.records = records;
  selected_view_.winner_by_root = selected_.data();
  return {};
}

Status CandidateEvaluator::refactor_followup(const FollowupInput& in, const detail::HashView& hash,
                                             std::uint32_t max_depth, unsigned max_leaves,
                                             std::uint32_t& candidates) {
  const auto g = in.graph;
  const auto a = in.analysis;
  const auto n = in.count;
  if (auto status = matches_.reserve(3); !status) return status;
  auto* count = matches_.data();
  auto* selected = count + 1;
  if (auto status = detail::check(cudaMemsetAsync(count, 0, 3 * sizeof(*count)),
                                  "initialize GPU refactor candidate and winner counts");
      !status) return status;
  // Every listed root is evaluated with the cut of the full scan, on every graph.
  View view{g.fanin0, g.fanin1, a.fanout, a.level, nullptr, g.first_and, g.node_count};
  view.follow_up = true;
  view.dc_support = refactor_dc_support_;
  // Long follow-up lists also benefit from grouping roots. Keep the input
  // list intact for the caller and use the overflow list as-is on replay.
  const auto* ordered = in.roots;
  if (n >= 131072 && n < detail::kSparseCandidateAnds) {
    if (auto status = claims_.reserve_released(n); !status) return status;
    if (auto status = detail::group_roots(view, in.roots, n, claims_.data(), nullptr); !status)
      return status;
    ordered = claims_.data();
  }
  const auto stack = reserved_stack();
  const auto evaluate = [&](RefactorCandidate* records, std::uint32_t capacity,
                            const NodeId* list, std::uint32_t listed, NodeId* overflow) -> Status {
    const auto launch = [&]<unsigned Words, bool Dc>() -> Status {
      using Scratch = RootScratch<Packed, Words, Dc>;
      if (auto status = detail::scratch_thread_cap(scratch_threads_); !status) return status;
      const auto roots = list ? list : ordered;
      const auto work = list ? listed : n;
      const auto threads = std::min(work, scratch_threads_);
      Scratch* scratch = nullptr;
      if (stack < sizeof(Scratch) + kRootFrameBytes) {
        if (auto status = kernel_scratch_.reserve_released(
                scratch_slots(threads) * (sizeof(Scratch) / sizeof(std::uint32_t)));
            !status) return status;
        scratch = reinterpret_cast<Scratch*>(kernel_scratch_.data());
      }
      const auto shift = followup_shift(work, scratch_threads_);
      const auto run = [&]<bool InFrame>() {
        evaluate_refactor_roots<Words, Packed, InFrame, Dc>
            <<<detail::blocks(threads << shift), detail::kBlockSize>>>(
                view, hash, max_leaves, max_depth, false, kRefactorFirstCutLeaves, false,
                capacity, count, records, nullptr, scratch, threads, in.found, roots, work,
                overflow, shift);
      };
      if (scratch) run.template operator()<false>();
      else run.template operator()<true>();
      return detail::check(cudaGetLastError(), "evaluate follow-up refactor roots");
    };
    const auto sized = [&]<bool Dc>() -> Status {
      return max_leaves <= kSmallLeaves ? launch.template operator()<kSmallWords, Dc>()
                                        : launch.template operator()<refactor_detail::kMaxWords, Dc>();
    };
    return view.dc_support ? sized.template operator()<true>() : sized.template operator()<false>();
  };
  // Few roots have a candidate. An overflowing attempt evaluates only the roots that did not fit.
  if (auto status = collect_candidates<RefactorCandidate>(results_, n, n / 16 + 1024, false,
                                                          count, nullptr, candidates, evaluate);
      !status) return status;
  const auto* records = reinterpret_cast<const RefactorCandidate*>(results_.data());
  if (!candidates) return {};
  return detail::choose_candidates(in.capacity, candidates, records, count, selected, claims_,
                                   selected_, false, selected_view_, nullptr, ordered != in.roots,
                                   true);
}

}  // namespace aig::gpu
