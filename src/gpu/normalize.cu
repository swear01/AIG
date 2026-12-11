// Normalization of a graph read from a file, on the device. See "讀入" in docs/architecture.md.
//
// The host decodes the AIGER bytes into a topological graph and uploads it as it is. The
// device then gives it the canonical form of canonicalize() (aig/canon.hpp), which stays on
// the host only as the tests' reference:
//   1. strash: in ID order, every AND maps its fanins to their classes, folds the trivial
//      cases (constant, x & x, x & !x) and otherwise inserts the pair into a hash table. A
//      slot of the table is a class; its representative is its lowest AND.
//   2. liveness: from the outputs, over the representatives in falling ID order.
//   3. numbering: the live representatives keep their order, so the result is the graph
//      the sequential canonicalizer builds, node for node.
// Both walks let a node wait for others in ID order, as the match kernel of checkpoint.cu
// does: blocks take their node ranges by ticket, and a node waits only for nodes of earlier
// tickets or of its own block.
#include "gpu/rewrite.hpp"

#include <bit>

#include <cub/device/device_scan.cuh>
#include <cuda/atomic>

#include "input.cuh"
#include "internal.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#error "normalize.cu needs compute capability 7.0 or later"
#endif

namespace aig::gpu {
namespace detail {
namespace {

constexpr Lit kPendingLit = 0xfefefefeu;  // memset byte 0xfe; never a class literal
constexpr unsigned long long kEmptyKey = ~0ull;
constexpr std::uint32_t kLive = 0x80000000u;

// Per slot: the fanin pair of the class, its lowest AND (then its new ID), and the count of
// representatives that read it, with kLive once a live one does or an output names it.
// The literal of the class in slot s is make_lit(first_and + s).
struct Classes {
  unsigned long long* keys;
  std::uint32_t* rep;
  std::uint32_t* users;
  std::uint32_t mask;
  NodeId first_and;

  __device__ bool is_and(Lit l) const { return (l >> 1) >= first_and; }
  __device__ std::uint32_t slot(Lit l) const { return (l >> 1) - first_and; }
};

__device__ __forceinline__ std::uint64_t mix(std::uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdull;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ull;
  x ^= x >> 33;
  return x;
}

__device__ Lit wait_class(const Lit* cls, NodeId id) {
  cuda::atomic_ref<Lit, cuda::thread_scope_device> slot(const_cast<Lit&>(cls[id]));
  Lit value;
  while ((value = slot.load(cuda::memory_order_acquire)) == kPendingLit) __nanosleep(32);
  return value;
}

__global__ void strash(AigView raw, Classes c, Lit* cls, std::uint32_t* ticket) {
  __shared__ std::uint32_t block;
  if (threadIdx.x == 0) block = atomicAdd(ticket, 1u);
  __syncthreads();
  const std::uint64_t k64 = std::uint64_t{block} * blockDim.x + threadIdx.x;
  if (k64 >= raw.node_count) return;
  const auto k = static_cast<NodeId>(k64);
  Lit out = k << 1;
  if (k >= raw.first_and) {
    const Lit f0 = raw.fanin0[k], f1 = raw.fanin1[k];
    Lit a = wait_class(cls, f0 >> 1) ^ (f0 & 1u);
    Lit b = wait_class(cls, f1 >> 1) ^ (f1 & 1u);
    if (a > b) {
      const Lit t = a;
      a = b;
      b = t;
    }
    if (a == kLitFalse) out = kLitFalse;
    else if (a == kLitTrue) out = b;
    else if (a == b) out = a;
    else if ((a >> 1) == (b >> 1)) out = kLitFalse;
    else {
      const unsigned long long key = (static_cast<unsigned long long>(a) << 32) | b;
      auto s = static_cast<std::uint32_t>(mix(key)) & c.mask;
      for (;; s = (s + 1) & c.mask) {
        const auto prior = atomicCAS(c.keys + s, kEmptyKey, key);
        if (prior == kEmptyKey || prior == key) break;
      }
      atomicMin(c.rep + s, k);
      out = (c.first_and + s) << 1;
    }
  }
  cuda::atomic_ref<Lit, cuda::thread_scope_device>(cls[k]).store(out, cuda::memory_order_release);
}

// Whether AND k is the lowest AND of its class.
__device__ __forceinline__ bool represents(const Classes& c, const Lit* cls, NodeId k) {
  const Lit l = cls[k];
  return c.is_and(l) && c.rep[c.slot(l)] == k;
}

__global__ void count_users(AigView raw, Classes c, const Lit* cls) {
  const std::uint64_t k64 = std::uint64_t{raw.first_and} + thread_index();
  if (k64 >= raw.node_count) return;
  const auto k = static_cast<NodeId>(k64);
  if (!represents(c, cls, k)) return;
  const auto key = c.keys[c.slot(cls[k])];
  for (const Lit x : {static_cast<Lit>(key >> 32), static_cast<Lit>(key)}) {
    if (c.is_and(x)) atomicAdd(c.users + c.slot(x), 1u);
  }
}

__global__ void mark_outputs(AigView raw, Classes c, const Lit* cls) {
  const auto j = thread_index();
  if (j >= raw.po_count) return;
  const Lit p = raw.pos[j];
  const Lit l = cls[p >> 1];
  if (c.is_and(l)) atomicOr(c.users + c.slot(l), kLive);
}

// Representatives from the highest down: each waits until every representative that reads
// it is done, then passes on whether it is live.
__global__ void mark_live(AigView raw, Classes c, const Lit* cls, std::uint32_t* ticket) {
  __shared__ std::uint32_t block;
  if (threadIdx.x == 0) block = atomicAdd(ticket, 1u);
  __syncthreads();
  const std::uint64_t i = std::uint64_t{block} * blockDim.x + threadIdx.x;
  const std::uint64_t ands = raw.node_count - raw.first_and;
  if (i >= ands) return;
  const auto k = static_cast<NodeId>(raw.node_count - 1 - i);
  if (!represents(c, cls, k)) return;
  const auto s = c.slot(cls[k]);
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device> own(c.users[s]);
  std::uint32_t value;
  while (((value = own.load(cuda::memory_order_acquire)) & ~kLive) != 0) __nanosleep(32);
  const bool live = value & kLive;
  const auto key = c.keys[s];
  for (const Lit x : {static_cast<Lit>(key >> 32), static_cast<Lit>(key)}) {
    if (!c.is_and(x)) continue;
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device> users(c.users[c.slot(x)]);
    // The bit is set before the count falls, in the order of the one word.
    if (live) users.fetch_or(kLive, cuda::memory_order_relaxed);
    users.fetch_sub(1u, cuda::memory_order_release);
  }
}

// Counts the representatives no representative reads and no output names. Without one,
// every representative is live: the highest dead one would have only live readers.
__global__ void count_unread(AigView raw, Classes c, const Lit* cls, std::uint32_t* unread) {
  const std::uint64_t k64 = std::uint64_t{raw.first_and} + thread_index();
  if (k64 >= raw.node_count) return;
  const auto k = static_cast<NodeId>(k64);
  if (represents(c, cls, k) && c.users[c.slot(cls[k])] == 0) atomicAdd(unread, 1u);
}

__global__ void flag_kept(AigView raw, Classes c, const Lit* cls, bool all_live,
                          std::uint32_t* kept) {
  const auto i = thread_index();
  const std::uint64_t ands = raw.node_count - raw.first_and;
  if (i > ands) return;
  const auto k = static_cast<NodeId>(raw.first_and + i);
  kept[i] = i < ands && represents(c, cls, k) &&
            (all_live || (c.users[c.slot(cls[k])] & kLive));
}

// After the scan: a kept representative writes its new ID over the lowest AND of its slot.
__global__ void number_kept(AigView raw, Classes c, const Lit* cls, const std::uint32_t* scan) {
  const auto i = thread_index();
  if (std::uint64_t{i} >= std::uint64_t{raw.node_count} - raw.first_and) return;
  if (scan[i + 1] == scan[i]) return;
  c.rep[c.slot(cls[raw.first_and + i])] = raw.first_and + scan[i];
}

__device__ __forceinline__ Lit renumber(const Classes& c, Lit l) {
  return c.is_and(l) ? (c.rep[c.slot(l)] << 1) | (l & 1u) : l;
}

__global__ void write_nodes(AigView raw, Classes c, const Lit* cls, const std::uint32_t* scan,
                            Lit* f0, Lit* f1) {
  const auto i = thread_index();
  if (i < raw.first_and) {
    f0[i] = raw.fanin0[i];
    f1[i] = raw.fanin1[i];
  }
  if (std::uint64_t{i} >= std::uint64_t{raw.node_count} - raw.first_and) return;
  if (scan[i + 1] == scan[i]) return;
  const auto key = c.keys[c.slot(cls[raw.first_and + i])];
  const Lit a = renumber(c, static_cast<Lit>(key >> 32)), b = renumber(c, static_cast<Lit>(key));
  const auto at = raw.first_and + scan[i];
  f0[at] = min(a, b);
  f1[at] = max(a, b);
}

__global__ void write_outputs(AigView raw, Classes c, const Lit* cls, Lit* pos) {
  const auto j = thread_index();
  if (j >= raw.po_count) return;
  const Lit p = raw.pos[j];
  pos[j] = renumber(c, cls[p >> 1] ^ (p & 1u));
}

Status launched(const char* what) { return check(cudaGetLastError(), what); }

}  // namespace

// Writes the canonical form of `raw`, a graph that passed the order check, to `out` in the
// layout of an uploaded input, and its view to `view`.
Status normalize(AigView raw, WordBuffer& out, AigView& view, WordBuffer& scratch) {
  const std::uint32_t ands = raw.node_count - raw.first_and;
  // At most half full: the classes are at most the ANDs.
  const std::size_t capacity = std::bit_ceil(std::max<std::size_t>(2 * std::size_t{ands}, 2));
  if (std::uint64_t{raw.first_and} + capacity > kMaxNodeId)
    return std::unexpected("normalize: the graph is too large for class literals");
  std::size_t scan_bytes = 0;
  auto* none = static_cast<std::uint32_t*>(nullptr);
  if (auto status = check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, none, none,
                                                        std::size_t{ands} + 1),
                          "size normalize scan");
      !status) return status;
  // keys (two words a slot), rep, users; then per node its class; the kept scan; two tickets
  // and the count of unread representatives; cub on a 256-byte boundary.
  const std::size_t temp_at =
      (4 * capacity + raw.node_count + (std::size_t{ands} + 1) + 3 + 63) / 64 * 64;
  const std::size_t words = temp_at + (scan_bytes + 3) / 4;
  if (auto status = scratch.reserve_released(words); !status) return status;
  auto* data = scratch.data();
  Classes c{reinterpret_cast<unsigned long long*>(data), data + 2 * capacity,
            data + 3 * capacity, static_cast<std::uint32_t>(capacity - 1), raw.first_and};
  auto* cls = data + 4 * capacity;
  auto* scan = cls + raw.node_count;
  auto* tickets = scan + ands + 1;
  auto* unread = tickets + 2;
  auto* temp = data + temp_at;
  const auto memset = [](void* p, int value, std::size_t bytes) {
    return check(cudaMemsetAsync(p, value, bytes), "clear normalize scratch");
  };
  if (auto status = memset(c.keys, 0xff, 3 * capacity * 4); !status) return status;  // keys, rep
  if (auto status = memset(c.users, 0, capacity * 4); !status) return status;
  if (auto status = memset(cls, 0xfe, std::size_t{raw.node_count} * 4); !status) return status;
  if (auto status = memset(tickets, 0, 12); !status) return status;
  if (raw.node_count) {
    strash<<<blocks(raw.node_count), kBlockSize>>>(raw, c, cls, tickets);
    if (auto status = launched("normalize strash"); !status) return status;
  }
  if (ands) {
    count_users<<<blocks(ands), kBlockSize>>>(raw, c, cls);
    if (auto status = launched("normalize users"); !status) return status;
  }
  if (raw.po_count) {
    mark_outputs<<<blocks(raw.po_count), kBlockSize>>>(raw, c, cls);
    if (auto status = launched("normalize outputs"); !status) return status;
  }
  std::uint32_t unread_count = 0;
  if (ands) {
    count_unread<<<blocks(ands), kBlockSize>>>(raw, c, cls, unread);
    if (auto status = launched("normalize unread"); !status) return status;
    if (auto status = copy_and_wait(&unread_count, unread, sizeof(unread_count),
                                    cudaMemcpyDeviceToHost, nullptr);
        !status) return status;
  }
  if (unread_count) {
    mark_live<<<blocks(ands), kBlockSize>>>(raw, c, cls, tickets + 1);
    if (auto status = launched("normalize liveness"); !status) return status;
  }
  flag_kept<<<blocks(ands + 1), kBlockSize>>>(raw, c, cls, unread_count == 0, scan);
  if (auto status = launched("normalize flags"); !status) return status;
  if (auto status = check(cub::DeviceScan::ExclusiveSum(temp, scan_bytes, scan, scan,
                                                        std::size_t{ands} + 1),
                          "normalize scan");
      !status) return status;
  std::uint32_t kept = 0;
  if (auto status = copy_and_wait(&kept, scan + ands, sizeof(kept), cudaMemcpyDeviceToHost,
                                  nullptr);
      !status) return status;
  if (ands) {
    number_kept<<<blocks(ands), kBlockSize>>>(raw, c, cls, scan);
    if (auto status = launched("normalize numbering"); !status) return status;
  }
  const std::uint32_t nodes = raw.first_and + kept;
  if (auto status = out.reserve_released(input_words(nodes, raw.po_count)); !status)
    return status;
  auto* f0 = out.data();
  view = {f0, f0 + nodes, f0 + 2 * std::size_t{nodes}, nodes, raw.first_and, raw.po_count};
  const auto width = std::max(raw.first_and, ands);
  if (width) {
    write_nodes<<<blocks(width), kBlockSize>>>(raw, c, cls, scan, f0, f0 + nodes);
    if (auto status = launched("normalize nodes"); !status) return status;
  }
  if (raw.po_count) {
    write_outputs<<<blocks(raw.po_count), kBlockSize>>>(raw, c, cls,
                                                        f0 + 2 * std::size_t{nodes});
    if (auto status = launched("normalize outputs"); !status) return status;
  }
  return check(cudaStreamSynchronize(nullptr), "normalize");
}

}  // namespace detail

Result<Snapshot> RewriteEngine::load(const Aig& raw) {
  // A smaller graph does not inherit the workspaces a larger one grew. They go before the
  // upload, so they never add to its peak; the published graph and its checkpoints stay
  // until the new graph stands, and a graph as large as the last ones keeps the buffers.
  if (raw.num_nodes() < sized_nodes_ && discard_workspaces(published_)) {
    evaluator_.refactor_density_[0] = evaluator_.refactor_density_[1] = {};
    balance_density_ = 0;
    sized_nodes_ = published_ >= 0 ? graphs_[published_].view().node_count : 0;
  }
  return with_memory_retry([&]() -> Result<Snapshot> {
    int slot = 0;
    while (slot == published_) ++slot;
    if (auto uploaded = upload_input(raw, slot); !uploaded) return std::unexpected(uploaded.error());
    auto& graph = graphs_[slot];
    const auto fail = [&](const Status& status) {
      cudaStreamSynchronize(nullptr);
      drop_input(slot);
      return std::unexpected(Error{ErrorCode::kUnsupported, status.error()});
    };
    {
      detail::WordBuffer out, scratch;
      AigView view;
      if (auto status = detail::normalize(graph.view(), out, view, scratch); !status)
        return fail(status);
      // The slot takes the canonical arrays; the raw ones go with `out`.
      graph.storage_.swap(out);
      graph.set_resident(view, 0);
    }
    if (auto status = analyze_current(graph); !status) return fail(status);
    if (auto admitted = admit_analyzed_input(slot, ~0u); !admitted)
      return std::unexpected(admitted.error());
    // The analysis served the depth. The first pass analyzes again, as it would after an
    // upload, so that the memory it holds is not added to that pass's peak.
    analysis_.view_ = {};
    analysis_.revision_ = 0;
    analysis_.ranked_revision_ = 0;
    graph.and_by_level_ = nullptr;
    graph.device_level_begin_ = nullptr;
    graph.level_begin_.clear();
    for (auto* buffer : {&analysis_.storage_, &analysis_.rank_scratch_, &graph.schedule_,
                         &graph.schedule_scan_}) {
      if (auto status = buffer->discard(); !status) return fail(status);
    }
    // A new graph: the old one and its checkpoints go only now that this one stands.
    versions_.reset();
    published_ = slot;
    const auto view = graph.view();
    return Snapshot{view.node_count - view.first_and, graph.depth()};
  });
}

}  // namespace aig::gpu
