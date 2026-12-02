#include "commit.cuh"

#include <algorithm>
#include <bit>

#include <cub/device/device_scan.cuh>

#include "internal.cuh"
#include "tiles.cuh"

namespace aig::gpu::detail {
namespace {

using Atomic = cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device>;
constexpr Lit kWaiting = kLitInvalid;
constexpr Lit kParked = kLitInvalid - 1;
constexpr unsigned kBuildPasses = 8;

struct State {
  CommitResult result;
  NodeId allocated;
  std::uint32_t next_tile[kBuildPasses];
  std::uint32_t depth_tile, live_tile;
  std::uint32_t parked[kBuildPasses];
};

struct Build {
  AigView graph;
  AnalysisView analysis;
  SelectedView selected;
  State* state;
  Lit* mapping;
  std::uint32_t* retry_level, *parked_at;
  NodeId* parent;
  NodeId* component_head, *next_member;
  std::uint32_t* next_edge;
  Lit* first;
  Lit* second;
  std::uint32_t* level;
  std::uint32_t* pending;
  std::uint32_t* live;
  NodeId* dense;
  NodeId* hash;
  std::size_t hash_mask;
  NodeId capacity;
  std::uint32_t bound;
};

__global__ void initialize(Build b) {
  const auto i = thread_index();
  if (i == 0) {
    *b.state = {};
    b.state->allocated = b.graph.first_and;
    b.state->result.candidates = *b.selected.candidate_count;
    b.state->result.winners = *b.selected.count;
    b.state->result.nodes = b.graph.node_count;
    b.state->result.depth = *b.analysis.depth;
  }
  if (!*b.selected.count) return;
  if (i < b.graph.node_count) {
    b.mapping[i] = kWaiting;
    b.retry_level[i] = kWaiting;
    b.parked_at[i] = 0;
    b.next_edge[i] = kWaiting;
    b.parent[i] = i;
    b.component_head[i] = 0;
  }
  if (i < b.capacity) {
    b.pending[i] = 0;
    if (i < b.graph.first_and) b.level[i] = 0;
  }
}

__device__ const ReplacementRecord* replacement(Build b, NodeId root) {
  const auto index = b.selected.winner_by_root[root];
  return index ? b.selected.records + index - 1 : nullptr;
}

// This matches the snapshot-order retry: forward references use their original
// level, and earlier roots use the updated level after accepting or dropping them.
struct Filter {
  Build b;

  __device__ std::uint32_t level(NodeId id) const {
    if (id < b.graph.first_and) return 0;
    const auto value = Atomic(b.retry_level[id]).load(cuda::memory_order_acquire);
    return value == kWaiting ? value : value & 0x7fffffffu;
  }

  __device__ bool operator()(NodeId root) const {
    const auto a = level(b.graph.fanin0[root] >> 1), c = level(b.graph.fanin1[root] >> 1);
    if (a == kWaiting || c == kWaiting) return false;
    auto next = 1 + max(a, c);
    if (const auto* rep = replacement(b, root)) {
      std::uint32_t local[rwr::kMaxSubgraphNodes]{};
      const auto level_of = [&](Lit lit) {
        const NodeId id = lit >> 1;
        if (id >= b.graph.node_count) return local[id - b.graph.node_count];
        return id < root ? level(id) : b.analysis.level[id];
      };
      for (std::uint32_t i = 0; i < rep->and_count; ++i) {
        const auto left = level_of(rep->ands[2 * i]), right = level_of(rep->ands[2 * i + 1]);
        if (left == kWaiting || right == kWaiting) return false;
        local[i] = 1 + max(left, right);
      }
      const auto alt = level_of(rep->output);
      if (alt == kWaiting) return false;
      if (std::uint64_t{alt} + b.analysis.rev_level[root] <= std::uint64_t{b.bound} + 1)
        next = alt | 0x80000000u;
    }
    Atomic(b.retry_level[root]).store(next, cuda::memory_order_release);
    return true;
  }
};

__global__ void filter_depth(Build b) {
  if (*b.selected.count) tile_traverse<false>(b.graph.node_count, b.graph.first_and,
                                               &b.state->depth_tile, Filter{b});
}

// The first claimant publishes its immutable fanin pair and level. Its ID was
// assigned after its fanins, so any consumer also receives a topological ID.
__device__ Lit intern(Build b, Lit x, Lit y) {
  const Lit a = min(x, y), c = max(x, y);
  if (a == 0 || (a ^ 1u) == c) return 0;
  if (a == 1 || a == c) return c;

  const NodeId node = atomicAdd(&b.state->allocated, 1);
  if (node >= b.capacity) {
    atomicExch(&b.state->result.overflow, 1u);
    // Let dependent threads finish; the whole round will be rejected.
    return kLitFalse;
  }
  b.first[node] = a;
  b.second[node] = c;
  b.level[node] = 1 + max(b.level[a >> 1], b.level[c >> 1]);
  auto key = (static_cast<unsigned long long>(a) << 32) | c;
  key ^= key >> 33;
  key *= 0xff51afd7ed558ccdULL;
  key ^= key >> 33;
  for (auto slot = key & b.hash_mask;; slot = (slot + 1) & b.hash_mask) {
    auto entry = Atomic(b.hash[slot]);
    auto owner = entry.load(cuda::memory_order_acquire);
    if (owner == 0 && entry.compare_exchange_strong(owner, node, cuda::memory_order_acq_rel)) {
      if ((a >> 1) >= b.graph.first_and) atomicAdd(b.pending + (a >> 1), 1);
      if ((c >> 1) >= b.graph.first_and) atomicAdd(b.pending + (c >> 1), 1);
      return node << 1;
    }
    if (b.first[owner] == a && b.second[owner] == c) {
      b.first[node] = kLitInvalid;
      return owner << 1;
    }
  }
}

struct Rebuild {
  Build b;
  DepthRetry retry;
  unsigned pass;

  __device__ Lit resolve(Lit lit, NodeId root) const {
    const auto id = lit >> 1;
    if (id < b.graph.first_and) return lit;
    const auto value = Atomic(b.mapping[id]).load(cuda::memory_order_acquire);
    if (value != kWaiting) return value ^ (lit & 1u);
    if (id >= root || Atomic(b.parked_at[id]).load(cuda::memory_order_acquire) == pass + 1)
      return kParked;
    return kWaiting;
  }

  __device__ bool park(NodeId root) const {
    Atomic(b.parked_at[root]).store(pass + 1, cuda::memory_order_release);
    atomicAdd(b.state->parked + pass, 1u);
    return true;
  }

  __device__ const ReplacementRecord* chosen(NodeId root) const {
    const auto* rep = replacement(b, root);
    if (!rep || Atomic(b.parked_at[root]).load(cuda::memory_order_relaxed) == kWaiting) return nullptr;
    if (retry == DepthRetry::selective && b.retry_level[root] < 0x80000000u) return nullptr;
    if (retry == DepthRetry::non_deepening && rep->match.level > b.analysis.level[root]) return nullptr;
    return rep;
  }

  __device__ bool operator()(NodeId root) const {
    auto output = Atomic(b.mapping[root]);
    if (pass && output.load(cuda::memory_order_relaxed) != kWaiting) return true;

    const auto* rep = chosen(root);
    Lit left[rwr::kMaxSubgraphNodes], right[rwr::kMaxSubgraphNodes];
    Lit out;
    if (rep) {
      // Resolve external operands before interning any local AND. A blocked
      // root can be retried without consuming slots or polluting the hash.
      const auto external = [&](Lit lit) {
        return (lit >> 1) < b.graph.node_count ? resolve(lit, root) : lit;
      };
      for (std::uint32_t i = 0; i < rep->and_count; ++i) {
        left[i] = external(rep->ands[2 * i]);
        right[i] = external(rep->ands[2 * i + 1]);
        if (left[i] == kParked || right[i] == kParked) return park(root);
        if (left[i] == kWaiting || right[i] == kWaiting) return false;
      }
      out = external(rep->output);
      if (out == kParked) return park(root);
      if (out == kWaiting) return false;
      // Raw local operands use the old node count as their base. Resolved
      // external operands can have equally large IDs, so test the raw operand.
      Lit local[rwr::kMaxSubgraphNodes]{};
      const auto local_or = [&](Lit raw, Lit mapped) {
        const auto id = raw >> 1;
        return id < b.graph.node_count ? mapped : local[id - b.graph.node_count] ^ (raw & 1u);
      };
      for (std::uint32_t i = 0; i < rep->and_count; ++i) {
        local[i] = intern(b, local_or(rep->ands[2 * i], left[i]),
                          local_or(rep->ands[2 * i + 1], right[i]));
      }
      out = local_or(rep->output, out);
      atomicAdd(&b.state->result.committed, 1u);
      cuda::atomic_ref<std::int64_t, cuda::thread_scope_device>(b.state->result.gain)
          .fetch_add(rep->match.gain, cuda::memory_order_relaxed);
    } else {
      const auto a = resolve(b.graph.fanin0[root], root);
      const auto c = resolve(b.graph.fanin1[root], root);
      if (a == kParked || c == kParked) return park(root);
      if (a == kWaiting || c == kWaiting) return false;
      out = intern(b, a, c);
    }
    output.store(out, cuda::memory_order_release);
    return true;
  }
};

__global__ void rebuild(Build b, DepthRetry retry, unsigned pass) {
  if (!*b.selected.count || (pass && !b.state->parked[pass - 1])) return;
  if (pass > 1 && b.state->parked[pass - 1] == b.state->parked[pass - 2]) {
    if (thread_index() == 0) b.state->parked[pass] = b.state->parked[pass - 1];
    return;
  }
  tile_traverse<false>(b.graph.node_count, b.graph.first_and, b.state->next_tile + pass,
                       Rebuild{b, retry, pass});
}

// Only unresolved edges participate. Include the original fanins of chosen
// roots so dropping a cyclic replacement never joins two active DFS stacks.
__device__ NodeId component_of(NodeId* parent, NodeId node) {
  for (;;) {
    const auto to = Atomic(parent[node]).load(cuda::memory_order_relaxed);
    if (to == node) return node;
    const auto next = Atomic(parent[to]).load(cuda::memory_order_relaxed);
    atomicMin(parent + node, next);
    node = next;
  }
}

__device__ void connect_unresolved(Build b, NodeId node, Lit lit) {
  const auto id = lit >> 1;
  if (id < b.graph.first_and || id >= b.graph.node_count || b.mapping[id] != kWaiting) return;
  for (;;) {
    const auto a = component_of(b.parent, node), c = component_of(b.parent, id);
    if (a == c) return;
    const auto hi = max(a, c);
    if (atomicCAS(b.parent + hi, hi, min(a, c)) == hi) return;
  }
}

__global__ void group_unresolved(Build b, DepthRetry retry) {
  const auto node = b.graph.first_and + thread_index();
  if (!b.state->parked[kBuildPasses - 1] || node >= b.graph.node_count ||
      b.mapping[node] != kWaiting) return;
  connect_unresolved(b, node, b.graph.fanin0[node]);
  connect_unresolved(b, node, b.graph.fanin1[node]);
  if (const auto* rep = Rebuild{b, retry, kBuildPasses - 1}.chosen(node)) {
    for (unsigned i = 0; i < 2 * rep->and_count; ++i)
      connect_unresolved(b, node, rep->ands[i]);
    connect_unresolved(b, node, rep->output);
  }
}

__global__ void list_unresolved(Build b) {
  const auto node = b.graph.first_and + thread_index();
  if (!b.state->parked[kBuildPasses - 1] || node >= b.graph.node_count ||
      b.mapping[node] != kWaiting) return;
  const auto component = component_of(b.parent, node);
  b.next_member[node] = atomicExch(b.component_head + component, node);
}

// Each remaining component resolves independently in dependency order.
// The DFS rewinds to the last chosen root on a cycle and restores its fanins.
__global__ void finish_unresolved(Build b, DepthRetry retry) {
  const auto component = b.graph.first_and + thread_index();
  if (!b.state->parked[kBuildPasses - 1] || component >= b.graph.node_count) return;
  const Rebuild step{b, retry, kBuildPasses - 1};
  for (NodeId root = b.component_head[component]; root; root = b.next_member[root]) {
    if (b.mapping[root] != kWaiting) continue;
    b.parent[root] = 0;
    b.next_edge[root] = 0;
    for (NodeId node = root; node;) {
      const auto* rep = step.chosen(node);
      const auto edge_count = rep ? 2 * rep->and_count + 1 : 2;
      auto& next = b.next_edge[node];
      if (next == edge_count) {
        if (!step(node) || b.mapping[node] == kWaiting) {
          atomicAdd(&b.state->result.unresolved, 1u);
          return;
        }
        next = kWaiting;
        node = b.parent[node];
        continue;
      }
      const auto edge = next++;
      const Lit lit = rep ? (edge + 1 == edge_count ? rep->output : rep->ands[edge]) :
                            (edge ? b.graph.fanin1[node] : b.graph.fanin0[node]);
      const NodeId child = lit >> 1;
      if (child < b.graph.first_and || child >= b.graph.node_count || b.mapping[child] != kWaiting)
        continue;
      if (b.next_edge[child] == kWaiting) {
        b.parent[child] = node;
        b.next_edge[child] = 0;
        node = child;
        continue;
      }
      // Rewind the open path to the last replaced root on the cycle.
      NodeId drop = node;
      while (drop != child && !step.chosen(drop)) drop = b.parent[drop];
      if (!step.chosen(drop)) {
        atomicAdd(&b.state->result.unresolved, 1u);
        return;
      }
      while (node != drop) {
        b.next_edge[node] = kWaiting;
        node = b.parent[node];
      }
      b.next_edge[drop] = 0;
      b.parked_at[drop] = kWaiting;
      atomicAdd(&b.state->result.dropped, 1u);
    }
  }
}

__global__ void prepare_compact(Build b) {
  if (b.state->result.overflow) {
    b.state->result.unresolved = 1;
    return;
  }
  if (*b.selected.count && !b.state->result.unresolved) b.state->result.depth = 0;
}

__device__ Lit output_lit(Build b, std::uint32_t i) {
  const Lit lit = b.graph.pos[i];
  return (lit >> 1) < b.graph.first_and ? lit : b.mapping[lit >> 1] ^ (lit & 1u);
}

__global__ void mark_outputs(Build b) {
  const auto i = thread_index();
  if (i >= b.graph.po_count || !*b.selected.count || b.state->result.unresolved) return;
  const auto id = output_lit(b, i) >> 1;
  atomicMax(&b.state->result.depth, b.level[id]);
  if (id >= b.graph.first_and) atomicExch(b.live + id, 1);
}

struct MarkLive {
  Build b;

  __device__ bool operator()(NodeId node) const {
    const auto a = b.first[node];
    if (a == kLitInvalid) return true;
    if (Atomic(b.pending[node]).load(cuda::memory_order_acquire)) return false;
    const auto left = a >> 1, right = b.second[node] >> 1;
    if (b.live[node]) {
      if (left >= b.graph.first_and) atomicExch(b.live + left, 1);
      if (right >= b.graph.first_and) atomicExch(b.live + right, 1);
    }
    if (left >= b.graph.first_and) Atomic(b.pending[left]).fetch_sub(1, cuda::memory_order_acq_rel);
    if (right >= b.graph.first_and) Atomic(b.pending[right]).fetch_sub(1, cuda::memory_order_acq_rel);
    return true;
  }
};

__global__ void mark_live(Build b) {
  if (*b.selected.count && !b.state->result.unresolved && b.state->result.depth <= b.bound) {
    tile_traverse<true>(b.state->allocated, b.graph.first_and, &b.state->live_tile, MarkLive{b});
  }
}

__global__ void compact(Build b, Lit* first, Lit* second, Lit* pos) {
  if (!*b.selected.count || b.state->result.unresolved || b.state->result.depth > b.bound) return;
  const auto i = thread_index();
  const auto translate = [&](Lit lit) {
    const NodeId id = lit >> 1;
    return id < b.graph.first_and ? lit : ((b.graph.first_and + b.dense[id]) << 1) ^ (lit & 1u);
  };
  if (i < b.graph.first_and) {
    first[i] = 0;
    second[i] = 0;
  } else if (i < b.state->allocated && b.live[i]) {
    const NodeId id = b.graph.first_and + b.dense[i];
    const Lit a = translate(b.first[i]), c = translate(b.second[i]);
    first[id] = min(a, c);
    second[id] = max(a, c);
  }
  if (i < b.graph.po_count) pos[i] = translate(output_lit(b, i));
  if (i == 0) {
    const auto last = b.capacity - 1;
    b.state->result.nodes = b.graph.first_and + b.dense[last] + b.live[last];
  }
}

}  // namespace

Status commit_device(AigView g, AnalysisView a, SelectedView selected, std::uint32_t max_depth,
                     DepthRetry retry, WordBuffer& scratch, WordBuffer& scan, WordBuffer& output,
                     AigView& view, CommitResult& result) {
  if (!selected.candidate_count || !selected.count ||
      (g.node_count > g.first_and && (!selected.records || !selected.winner_by_root))) {
    return std::unexpected("GPU commit requires a device selection");
  }
  // A local AND costs one unit of MFFC, and selected MFFCs are disjoint.
  const NodeId capacity = g.node_count + (g.node_count - g.first_and);
  const auto hash_size = std::bit_ceil(2 * std::size_t{capacity - g.first_and} + 1);
  constexpr std::size_t state_words = sizeof(State) / sizeof(std::uint32_t);
  static_assert(sizeof(State) % sizeof(std::uint32_t) == 0);
  if (auto status = scratch.reserve(state_words + 7 * std::size_t{g.node_count} +
                                    6 * std::size_t{capacity} + hash_size); !status) return status;
  if (auto status = output.reserve(2 * std::size_t{capacity} + g.po_count); !status)
    return status;
  auto* state = reinterpret_cast<State*>(scratch.data());
  auto* mapping = scratch.data() + state_words;
  auto* retry_level = mapping + g.node_count;
  auto* parked_at = retry_level + g.node_count;
  auto* parent = parked_at + g.node_count;
  auto* component_head = parent + g.node_count;
  auto* next_member = component_head + g.node_count;
  auto* next_edge = next_member + g.node_count;
  auto* first = next_edge + g.node_count;
  auto* second = first + capacity;
  auto* level = second + capacity;
  auto* pending = level + capacity;
  auto* live = pending + capacity;
  auto* dense = live + capacity;
  auto* hash = dense + capacity;
  Build b{g, a, selected, state, mapping, retry_level, parked_at, parent,
          component_head, next_member, next_edge,
          first, second, level, pending, live, dense,
          hash, hash_size - 1, capacity, max_depth};
  const auto tiles = tile_blocks(g.node_count - g.first_and);
  if (auto status = check(cudaMemsetAsync(hash, 0, hash_size * sizeof(*hash)), "clear commit hash");
      !status) return status;
  // Live flags must be initialized even when the selection is empty: the scan is unconditional.
  if (auto status = check(cudaMemsetAsync(live, 0, capacity * sizeof(*live)), "clear live flags");
      !status) return status;
  initialize<<<blocks(capacity), kBlockSize>>>(b);
  if (retry == DepthRetry::selective) filter_depth<<<tiles, kBlockSize>>>(b);
  for (unsigned pass = 0; pass < kBuildPasses; ++pass) {
    rebuild<<<tiles, kBlockSize>>>(b, retry, pass);
  }
  if (const auto ands = g.node_count - g.first_and; ands) {
    group_unresolved<<<blocks(ands), kBlockSize>>>(b, retry);
    list_unresolved<<<blocks(ands), kBlockSize>>>(b);
    finish_unresolved<<<blocks(ands), kBlockSize>>>(b, retry);
  }
  prepare_compact<<<1, 1>>>(b);
  if (g.po_count) mark_outputs<<<blocks(g.po_count), kBlockSize>>>(b);
  mark_live<<<tile_blocks(capacity - g.first_and), kBlockSize>>>(b);
  std::size_t bytes = 0;
  if (auto status = check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, live, dense, capacity),
                          "size GPU compaction"); !status) return status;
  if (auto status = scan.reserve((bytes + sizeof(*dense) - 1) / sizeof(*dense)); !status)
    return status;
  if (auto status = check(cub::DeviceScan::ExclusiveSum(scan.data(), bytes, live, dense, capacity),
                          "scan live GPU nodes"); !status) return status;

  auto* out0 = output.data();
  auto* out1 = out0 + capacity;
  auto* pos = out1 + capacity;
  compact<<<blocks(std::max(capacity, g.po_count)), kBlockSize>>>(b, out0, out1, pos);
  if (auto status = check(cudaGetLastError(), "GPU commit"); !status) return status;
  if (auto status = copy_and_wait(&result, &state->result, sizeof(result), cudaMemcpyDeviceToHost,
                                  nullptr); !status) return status;
  if (result.overflow) return std::unexpected("GPU commit exceeded rebuild capacity");
  view = {out0, out1, pos, result.nodes, g.first_and, g.po_count};
  return {};
}

}  // namespace aig::gpu::detail
