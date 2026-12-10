#include "gpu/evaluate.hpp"

#include <algorithm>
#include <cassert>
#include <string>
#include <type_traits>
#include <vector>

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
  NodeId cut[refactor_detail::kMaxLeaves];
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
    cut[leaves++] = id;
  }
  for (;;) {
    unsigned best = leaves, cost = 3; NodeId best_id = 0;
    for (unsigned i = 0; i < leaves; ++i) {
      const NodeId id = cut[i];
      if (id < g.first_and || refs[visit(id)] != 0) continue;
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
      cut[leaves++] = f;
    }
    ++cone;
  }
  mask[root] = cone >= 2 && (!active || active[root]);
  for (unsigned i = 0; i < leaves; ++i) {
    const NodeId id = cut[i];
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

// Where a thread's scratch lives. The CUDA runtime reserves the largest kernel frame for every
// thread the device can hold, so a kernel normally takes entry `thread` of a device buffer,
// which follows the threads launched. When an earlier kernel (resub) already made the runtime
// reserve enough stack, the frame costs nothing more and the buffer would only add to it.
template <class Scratch, bool InFrame>
struct ScratchSlot {
  __device__ Scratch& get(Scratch* buffer, std::uint32_t thread) { return buffer[thread]; }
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
    if (!refactor_detail::evaluate_root<std::remove_cv_t<decltype(lookup)>, kLocalAndCapacity, Words, Dc>(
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

template <unsigned Words, class Evaluation, bool InFrame, bool Dc, class Candidate>
__global__ void evaluate_refactor_roots(View graph, detail::HashView hash, unsigned max_leaves,
                                       std::uint32_t max_depth, bool zero_gain,
                                       unsigned first_cut_leaves, bool mffc_cut, std::uint32_t capacity,
                                       std::uint32_t* count, Candidate* candidates,
                                       const std::uint8_t* active,
                                       RootScratch<Evaluation, Words, Dc>* scratch,
                                       std::uint32_t threads, std::uint8_t* found = nullptr,
                                       const NodeId* list = nullptr, std::uint32_t listed = 0) {
  const auto thread = detail::thread_index();
  if (thread >= threads) return;
  ScratchSlot<RootScratch<Evaluation, Words, Dc>, InFrame> slot;
  auto& [packed, workspace] = slot.get(scratch, thread);
  const auto lookup = [&](Lit a, Lit b) { return hash.find(a, b); };
  constexpr auto own_capacity = std::extent_v<decltype(Candidate::own)>;
  constexpr auto prot_capacity = std::extent_v<decltype(Candidate::prot)>;
  const std::uint64_t roots = list ? listed : graph.num_nodes - graph.first_and;
  for (std::uint64_t index = thread; index < roots; index += threads) {
    const auto root = list ? list[index] : graph.first_and + static_cast<NodeId>(index);
    if (active && !active[root]) continue;
    if (!refactor_detail::evaluate_root<std::remove_cv_t<decltype(lookup)>, Evaluation::kCapacity,
                                        Words, Dc>(graph, root, max_leaves, max_depth, zero_gain,
                                               kLocalAndCapacity, lookup, packed, workspace,
                                               first_cut_leaves, mffc_cut)) continue;
    if (packed.n_local > kLocalAndCapacity) continue;
    if (packed.n_own > own_capacity || packed.n_prot > prot_capacity) continue;

    const auto slot = atomicAdd(count, 1u);
    if (found && packed.gain > 0) found[root] = 1;
    if (slot >= capacity) continue;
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
    for (auto* p : ptrs) cudaFree(p);
  }
  template <class T> T* alloc(std::size_t n) {
    void* p = nullptr;
    if (allocation_error != cudaSuccess) return nullptr;
    allocation_error = cudaMalloc(&p, n * sizeof(T));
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
// starting from the primary outputs. A node joins a frontier once, so each list holds them all.
Status partition_roots(const View& view, const AigView& graph, unsigned max_leaves,
                       const std::uint8_t* active, std::uint8_t* mask, DeviceBuffers& buffers,
                       cudaStream_t stream, std::uint32_t* mask_roots) {
  const auto nodes = view.num_nodes;
  const std::uint32_t capacity = nodes - view.first_and;
  auto* claimed = buffers.alloc<std::uint32_t>(nodes / 32 + 1);
  auto* lists = buffers.alloc<std::uint32_t>(2 * std::size_t{capacity});
  auto* counts = buffers.alloc<std::uint32_t>(2);
  if (!counts) return detail::check(buffers.allocation_error, "allocate GPU refactor partition");
  cudaMemsetAsync(claimed, 0, (nodes / 32 + 1) * sizeof(std::uint32_t), stream);
  cudaMemsetAsync(mask, 0, nodes, stream);
  cudaMemsetAsync(counts, 0, 2 * sizeof(std::uint32_t), stream);
  auto* current = lists;
  auto* next = lists + capacity;
  seed_po_frontier<<<detail::blocks(graph.po_count), detail::kBlockSize, 0, stream>>>(
      view, graph.pos, graph.po_count, claimed, current, counts, capacity);
  if (auto status = detail::check(cudaGetLastError(), "seed_po_frontier"); !status) return status;
  std::uint32_t n = 0;
  for (;;) {
    if (auto status = detail::copy_and_wait(&n, counts, sizeof(n), cudaMemcpyDeviceToHost, stream);
        !status) return status;
    if (n > capacity) return std::unexpected("GPU refactor partition claimed a root twice");
    if (n == 0) break;
    cudaMemsetAsync(counts, 0, sizeof(std::uint32_t), stream);
    partition_level<<<detail::blocks(n), detail::kBlockSize, 0, stream>>>(
        view, max_leaves, current, n, claimed, mask, active, next, counts, capacity);
    if (auto status = detail::check(cudaGetLastError(), "partition_level"); !status) return status;
    std::swap(current, next);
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

// A separate launch makes reallocations countable in CUDA traces.
__global__ void reset_refactor_count_for_growth(std::uint32_t* count) {
  *count = 0;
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
    if (auto status = partition_roots(view, g, max_leaves, active, mask, partition_buffers, stream,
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
            std::size_t{threads} * (sizeof(Scratch) / sizeof(std::uint32_t)));
        !status) return status;
    scratch = reinterpret_cast<Scratch*>(kernel_scratch_.data());
    return {};
  };
  const auto collect = [&]<class Candidate, bool Sparse>() -> Status {
    static_assert(sizeof(Candidate) % sizeof(std::uint32_t) == 0);
    using Evaluation = std::conditional_t<Sparse, PackedReplacement<kLocalAndCapacity>, Packed>;
    constexpr auto candidate_words = sizeof(Candidate) / sizeof(std::uint32_t);
    const auto evaluate = [&](std::uint32_t capacity) {
      const auto words = std::size_t{capacity} * candidate_words;
      if (auto status = results_.reserve_released(words); !status) return status;
      auto* records = reinterpret_cast<Candidate*>(results_.data());
      const auto launch = [&]<unsigned Words, bool Dc>() -> Status {
        RootScratch<Evaluation, Words, Dc>* scratch = nullptr;
        std::uint32_t threads = 0;
        if (auto status = reserve_scratch(ands, scratch, threads); !status) return status;
        const auto run = [&]<bool InFrame>() {
          evaluate_refactor_roots<Words, Evaluation, InFrame, Dc>
              <<<detail::blocks(threads), detail::kBlockSize, 0, stream>>>(
                  view, hash, max_leaves, max_depth, zero_gain, first_cut_leaves, mffc_cut,
                  capacity, count, records, active, scratch, threads, found);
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
    std::uint32_t size = ands;
    if constexpr (Sparse) {
      // Each masked root contributes at most one record. Keep the existing
      // speculative allocation limit, even for a large mask or learned density.
      const auto limit = std::uint64_t{ands} * 9 / 16;
      // Zero-gain refactor can accept every masked root. Positive-gain
      // candidates are typically sparse, so start with a fraction of the mask.
      const auto initial_guess = zero_gain ? mask_roots : (mask_roots + 31) / 32;
      const auto estimate = similar ? (((std::uint64_t{ands} * seen.per_2_20) >> 20) * 5 / 4) + 1024
                                   : initial_guess;
      auto capacity = static_cast<std::uint32_t>(std::min(limit, estimate));
      bool speculative = capacity != 0;
      for (;;) {
        if (auto status = evaluate(capacity); !status) {
          // The exact candidate allocation can fit even if the initial guess does not.
          if (!speculative ||
              status.error() != std::string("cudaMalloc: ") + cudaGetErrorString(cudaErrorMemoryAllocation))
            return status;
          cudaGetLastError();
          capacity = 0;
          speculative = false;
          continue;
        }
        if (auto status = detail::copy_and_wait(&size, count, sizeof(size),
                                               cudaMemcpyDeviceToHost, stream); !status) return status;
        if (size <= capacity) break;
        // The truncated attempt only reports the required size. Retry the entire
        // batch after growing so selection never sees partial records.
        capacity = size;
        speculative = false;
        reset_refactor_count_for_growth<<<1, 1, 0, stream>>>(count);
        if (auto status = detail::check(cudaGetLastError(), "reset GPU refactor candidate count");
            !status) return status;
      }
      seen = {(std::uint64_t{size} << 20) / ands + 1, ands, max_leaves};
      if (!size) {
        selected_view_ = {count, selected, nullptr, nullptr};
        return {};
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

Status CandidateEvaluator::refactor_followup(const FollowupInput& in, const detail::HashView& hash,
                                             std::uint32_t max_depth, unsigned max_leaves,
                                             std::uint32_t& candidates) {
  const auto g = in.graph;
  const auto a = in.analysis;
  const auto n = in.count;
  if (auto status = matches_.reserve(2); !status) return status;
  auto* count = matches_.data();
  auto* selected = count + 1;
  if (auto status = detail::check(cudaMemsetAsync(count, 0, 2 * sizeof(*count)),
                                  "initialize GPU refactor candidate and winner counts");
      !status) return status;
  // Every listed root is evaluated with the cut of the full scan, on every graph.
  View view{g.fanin0, g.fanin1, a.fanout, a.level, nullptr, g.first_and, g.node_count};
  view.follow_up = true;
  view.dc_support = refactor_dc_support_;
  constexpr auto candidate_words = sizeof(RefactorCandidate) / sizeof(std::uint32_t);
  const auto stack = reserved_stack();
  RefactorCandidate* records = nullptr;
  const auto launch = [&]<unsigned Words, bool Dc>(std::uint32_t capacity) -> Status {
    using Scratch = RootScratch<Packed, Words, Dc>;
    if (auto status = detail::scratch_thread_cap(scratch_threads_); !status) return status;
    const auto threads = std::min(n, scratch_threads_);
    Scratch* scratch = nullptr;
    if (stack < sizeof(Scratch) + kRootFrameBytes) {
      if (auto status = kernel_scratch_.reserve_released(
              std::size_t{threads} * (sizeof(Scratch) / sizeof(std::uint32_t)));
          !status) return status;
      scratch = reinterpret_cast<Scratch*>(kernel_scratch_.data());
    }
    const auto run = [&]<bool InFrame>() {
      evaluate_refactor_roots<Words, Packed, InFrame, Dc>
          <<<detail::blocks(threads), detail::kBlockSize>>>(
              view, hash, max_leaves, max_depth, false, kRefactorFirstCutLeaves, false, capacity,
              count, records, nullptr, scratch, threads, in.found, in.roots, n);
    };
    if (scratch) run.template operator()<false>();
    else run.template operator()<true>();
    return detail::check(cudaGetLastError(), "evaluate follow-up refactor roots");
  };
  // Few roots have a candidate. A truncated attempt reports the size to retry with.
  for (auto capacity = std::min<std::uint32_t>(n, n / 16 + 1024);; capacity = candidates) {
    if (auto status = results_.reserve_released(std::size_t{capacity} * candidate_words);
        !status)
      return status;
    records = reinterpret_cast<RefactorCandidate*>(results_.data());
    if (auto status = max_leaves <= kSmallLeaves
                          ? (view.dc_support ? launch.template operator()<kSmallWords, true>(capacity)
                                             : launch.template operator()<kSmallWords, false>(capacity))
                          : (view.dc_support
                                 ? launch.template operator()<refactor_detail::kMaxWords, true>(capacity)
                                 : launch.template operator()<refactor_detail::kMaxWords, false>(capacity));
        !status) return status;
    if (auto status = detail::copy_and_wait(&candidates, count, sizeof(candidates),
                                            cudaMemcpyDeviceToHost, nullptr); !status)
      return status;
    if (candidates <= capacity) break;
    if (auto status = detail::check(cudaMemsetAsync(count, 0, sizeof(*count)),
                                    "reset GPU refactor candidate count"); !status) return status;
  }
  if (!candidates) return {};
  return detail::choose_candidates(in.capacity, candidates, records, count, selected, claims_,
                                   selected_, false, selected_view_, nullptr, false, true);
}

}  // namespace aig::gpu
