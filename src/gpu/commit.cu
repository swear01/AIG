#include "commit.cuh"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include "followup.cuh"
#include "gpu/capacity.hpp"
#include "internal.cuh"
#include "rank_levels.cuh"
#include "tiles.cuh"

// The rebuild kernels let a thread wait for a node of its own warp, which needs the
// independent thread scheduling of Volta and later.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#error "commit.cu needs compute capability 7.0 or later"
#endif

namespace aig::gpu::detail {
namespace {

using Atomic = cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device>;
constexpr Lit kWaiting = kLitInvalid;
constexpr Lit kParked = kLitInvalid - 1;
constexpr unsigned kBuildPasses = 8;
constexpr std::uint32_t kBudgetRejected = 2;
constexpr std::uint32_t kSingleCycleChild = 1u << 31;

struct State {
  CommitResult result;
  NodeId allocated;
  std::uint32_t next_tile[kBuildPasses];
  std::uint32_t depth_tile;
  std::uint32_t parked[kBuildPasses];
  std::uint32_t edge_tail, ready_read, ready_write, active, changed;
  std::uint32_t uphill;     // replacements naming a node at or above their root's level
  std::uint32_t signal[2];  // unmet cap, changed decision
};

struct Ready {
  std::uint32_t* heads;
  std::uint32_t* dependencies;
  NodeId* tasks;
  NodeId* users;
  std::uint32_t* links;
  std::uint32_t ands;
  std::uint32_t record_edges;
  std::uint32_t* cycle_offsets;
};

struct Build {
  AigView graph;
  AnalysisView analysis;
  SelectedView selected;
  State* state;
  Lit* mapping;
  std::uint32_t* required, *parked_at;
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
  // For the follow-up rounds: one word per new node, and the old roots with a candidate.
  std::uint32_t* info;
  const std::uint8_t* found;

  __device__ std::uint32_t info_word(NodeId old) const {
    return kInfoSame | (found && old >= graph.first_and && found[old] ? kInfoCarry : 0u) |
           (min(analysis.fanout[old], kInfoFanoutMerged - 1) << kInfoFanoutShift);
  }
};

__global__ void initialize(Build b, bool parallel, std::uint32_t old_depth) {
  const auto i = thread_index();
  if (i == 0) {
    // Zero every word; a member-wise store can leave bytes the host later copies back.
    auto* words = reinterpret_cast<std::uint32_t*>(b.state);
    for (unsigned w = 0; w < sizeof(State) / sizeof(std::uint32_t); ++w) words[w] = 0;
    b.state->allocated = parallel ? b.graph.node_count : b.graph.first_and;
    if (b.selected.candidate_count) {
      b.state->result.candidates = *b.selected.candidate_count;
      b.state->result.winners = *b.selected.count;
    }
    b.state->result.nodes = b.graph.node_count;
    b.state->result.depth = b.analysis.depth ? *b.analysis.depth : old_depth;
  }
  if (!*b.selected.count) return;
  if (i < b.graph.node_count) {
    b.mapping[i] = kWaiting;
    if (b.parked_at) {
      b.parked_at[i] = 0;
      b.next_edge[i] = kWaiting;
      b.parent[i] = i;
      b.component_head[i] = 0;
    }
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

template <class Visit>
__device__ void budget_inputs(Build b, NodeId root, const ReplacementRecord* rep, Visit visit) {
  visit(b.graph.fanin0[root] >> 1);
  visit(b.graph.fanin1[root] >> 1);
  if (rep) {
    for (unsigned e = 0; e < 2 * rep->and_count; ++e) visit(rep->ands[e] >> 1);
    visit(rep->output >> 1);
  }
}

__global__ void initialize_budget(Build b) {
  const auto root = b.graph.first_and + thread_index();
  if (!*b.selected.count || root >= b.graph.node_count) return;
  const auto dist = b.analysis.rev_level[root] - 1;
  const auto cap = b.bound >= dist ? min(b.bound - dist, b.capacity) : 0;
  b.required[root] = max(b.analysis.level[root], cap);
  // These arrays are available until cycle recovery and compaction.
  b.next_member[root] = 0;
  b.dense[root] = 0;
}

__global__ void count_budget_dependencies(Build b) {
  const auto root = b.graph.first_and + thread_index();
  if (!*b.selected.count || root >= b.graph.node_count) return;
  budget_inputs(b, root, replacement(b, root), [&](NodeId id) {
    if (id >= b.graph.first_and && id < root) atomicAdd(b.next_member + id, 1u);
  });
}

// Process reverse old-ID order only where required by original or replacement
// edges. Conservatively reserve the original edges in case a cycle drops a root.
struct DepthBudget {
  Build b;

  __device__ bool operator()(NodeId root) const {
    if (Atomic(b.next_member[root]).load(cuda::memory_order_acquire)) return false;
    const auto* rep = replacement(b, root);
    bool ready = true;
    budget_inputs(b, root, rep, [&](NodeId id) {
      if (id > root && id < b.graph.node_count &&
          !Atomic(b.dense[id]).load(cuda::memory_order_acquire)) ready = false;
    });
    if (!ready) return false;

    const auto limit = b.required[root];
    const auto constrain = [&](NodeId id, std::uint32_t cap) {
      if (id >= b.graph.first_and && id < root) atomicMin(b.required + id, cap);
    };
    const auto left = b.graph.fanin0[root] >> 1, right = b.graph.fanin1[root] >> 1;
    constrain(left, limit ? limit - 1 : 0);
    constrain(right, limit ? limit - 1 : 0);
    bool keep = true;
    if (rep) {
      std::uint32_t local[rwr::kMaxSubgraphNodes]{};
      const auto level_of = [&](Lit lit) {
        const NodeId id = lit >> 1;
        if (id >= b.graph.node_count) return local[id - b.graph.node_count];
        return id < root ? b.analysis.level[id] : b.required[id];
      };
      for (std::uint32_t i = 0; i < rep->and_count; ++i) {
        local[i] = 1 + max(level_of(rep->ands[2 * i]), level_of(rep->ands[2 * i + 1]));
      }
      keep = level_of(rep->output) <= limit;
      if (keep) {
        // Fit already proves every reachable higher-ID input fits its cap.
        for (unsigned i = 0; i < rep->and_count; ++i) local[i] = kWaiting;
        const auto require = [&](Lit lit, std::uint32_t cap) {
          const auto id = lit >> 1;
          if (id < b.graph.node_count) {
            constrain(id, cap);
          } else {
            auto& need = local[id - b.graph.node_count];
            need = min(need, cap);
          }
        };
        require(rep->output, limit);
        for (unsigned i = rep->and_count; i-- > 0;) {
          if (local[i] == kWaiting) continue;
          const auto cap = local[i] ? local[i] - 1 : 0;
          require(rep->ands[2 * i], cap);
          require(rep->ands[2 * i + 1], cap);
        }
      }
    }
    budget_inputs(b, root, rep, [&](NodeId id) {
      if (id >= b.graph.first_and && id < root) {
        Atomic(b.next_member[id]).fetch_sub(1, cuda::memory_order_acq_rel);
      }
    });
    Atomic(b.dense[root]).store(keep ? 1u : kBudgetRejected, cuda::memory_order_release);
    return true;
  }
};

__global__ void assign_budget(Build b) {
  if (*b.selected.count) tile_traverse<true>(b.graph.node_count, b.graph.first_and,
                                              &b.state->depth_tile, DepthBudget{b});
}

__device__ std::size_t commit_slot(Lit a, Lit c, std::size_t mask) {
  auto key = (static_cast<unsigned long long>(a) << 32) | c;
  key ^= key >> 33;
  key *= 0xff51afd7ed558ccdULL;
  key ^= key >> 33;
  return key & mask;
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
  for (auto slot = commit_slot(a, c, b.hash_mask);; slot = (slot + 1) & b.hash_mask) {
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

// Builds one tree of more than kLocalBalanceLeaves leaves with all 32 lanes of a warp. Every
// lane calls it with the same arguments. The terms are sorted by (level, literal), then the
// earliest level is paired off in order, round by round: an odd last term is paired first in
// the next round. A joined term is one level later than its round, so the joined terms form a
// second queue ordered by level, and the pairs are those of joining the two earliest terms
// one at a time.
struct WideBalance {
  Build b;
  unsigned lane;

  static constexpr unsigned kAll = 0xffffffffu;

  __device__ std::uint32_t level(Lit lit) const { return b.level[lit >> 1]; }

  // Resolves the leaves from `checked` on into `work`. Stops at the first group with a leaf
  // that is not rebuilt yet and names that node in `blocked`.
  __device__ bool resolve(const Lit* leaves, Lit* work, std::uint32_t count,
                          std::uint32_t& checked, NodeId& blocked) const {
    for (; checked < count; checked += 32) {
      const auto i = checked + lane;
      NodeId missing = 0;
      if (i < count) {
        const auto lit = leaves[i];
        const auto id = lit >> 1;
        const auto mapped = id < b.graph.first_and
            ? id << 1 : Atomic(b.mapping[id]).load(cuda::memory_order_acquire);
        if (mapped == kWaiting) missing = id;
        else work[i] = mapped ^ (lit & 1u);
      }
      if (const auto waiting = __ballot_sync(kAll, missing != 0)) {
        blocked = __shfl_sync(kAll, missing, __ffs(waiting) - 1);
        return false;
      }
    }
    __syncwarp();
    return true;
  }

  // Stable radix sort by (level, literal), skipping the digits that do not differ. Each lane
  // moves one consecutive piece of the terms.
  __device__ void sort(Lit*& work, Lit*& spare, std::uint32_t count) const {
    const auto first = work[0];
    const auto first_level = level(first);
    std::uint32_t literals = 0, levels = 0;
    for (auto i = lane; i < count; i += 32) {
      literals |= work[i] ^ first;
      levels |= level(work[i]) ^ first_level;
    }
    for (int offset = 16; offset; offset >>= 1) {
      literals |= __shfl_xor_sync(kAll, literals, offset);
      levels |= __shfl_xor_sync(kAll, levels, offset);
    }
    const auto piece = (count + 31) / 32;
    const auto begin = min(lane * piece, count), end = min(begin + piece, count);
    for (unsigned shift = 0; shift < 64; shift += 4) {
      if (!(((shift < 32 ? literals >> shift : levels >> (shift - 32))) & 15u)) continue;
      const auto digit = [&](Lit lit) {
        return (shift < 32 ? lit >> shift : level(lit) >> (shift - 32)) & 15u;
      };
      std::uint32_t at[16] = {};
      for (auto i = begin; i < end; ++i) ++at[digit(work[i])];
      std::uint32_t sum = 0;
      for (auto& bucket : at) {
        auto up_to = bucket;  // of the lanes up to this one
        for (int offset = 1; offset < 32; offset <<= 1) {
          const auto below = __shfl_up_sync(kAll, up_to, offset);
          if (lane >= static_cast<unsigned>(offset)) up_to += below;
        }
        bucket = sum + up_to - bucket;
        sum += __shfl_sync(kAll, up_to, 31);
      }
      for (auto i = begin; i < end; ++i) {
        const Lit lit = work[i];
        spare[at[digit(lit)]++] = lit;
      }
      __syncwarp();
      auto* sorted = spare;
      spare = work;
      work = sorted;
    }
  }

  // Drops true and repeated terms of a sorted list. Equal and complementary literals have one
  // level, so they are neighbours. Returns false if the tree is constant false.
  __device__ bool deduplicate(Lit* work, std::uint32_t& count) const {
    std::uint32_t unique = 0;
    Lit last = kLitInvalid;  // of the group before
    for (std::uint32_t base = 0; base < count; base += 32) {
      const auto i = base + lane;
      const Lit lit = i < count ? work[i] : kLitTrue;
      const Lit below = __shfl_up_sync(kAll, lit, 1);
      const Lit previous = lane ? below : last;
      const bool zero = i < count && (lit == kLitFalse || (lit ^ 1u) == previous);
      if (__any_sync(kAll, zero)) return false;
      const bool keep = lit != kLitTrue && lit != previous;
      const auto kept = __ballot_sync(kAll, keep);
      last = __shfl_sync(kAll, lit, 31);
      if (keep) work[unique + __popc(kept & ((1u << lane) - 1))] = lit;
      __syncwarp();
      unique += __popc(kept);
    }
    count = unique;
    return true;
  }

  // One past the last term of [begin, end) that arrives by `arrival`. The terms are ordered.
  __device__ std::uint32_t arrived(const Lit* terms, std::uint32_t begin, std::uint32_t end,
                                   std::uint32_t arrival) const {
    while (begin < end) {
      const auto step = (end - begin + 31) / 32;
      const auto last = begin + (lane + 1) * step - 1;
      const bool whole = last < end && level(terms[last]) <= arrival;
      begin += __popc(__ballot_sync(kAll, whole)) * step;
      end = min(end, begin + step - 1);
    }
    return begin;
  }

  // Builds the tree over the resolved terms in `work`. `spare` holds `count` more words.
  __device__ Lit build(Lit* work, Lit* spare, std::uint32_t count) const {
    sort(work, spare, count);
    if (!deduplicate(work, count)) return kLitFalse;
    if (!count) return kLitTrue;
    std::uint32_t next = 0, head = 0, tail = 0;
    Lit odd = kLitInvalid;
    for (;;) {
      if (next == count && head == tail) return odd;
      const auto arrival = min(next < count ? level(work[next]) : kWaiting,
                               head < tail ? level(spare[head]) : kWaiting);
      const auto next_end = arrived(work, next, count, arrival);
      const auto head_end = arrived(spare, head, tail, arrival);
      const std::uint32_t carried = odd != kLitInvalid;
      const auto from_work = carried + next_end - next;
      const auto terms = from_work + head_end - head;
      const auto term = [&](std::uint32_t i) {
        if (i < carried) return odd;
        return i < from_work ? work[next + i - carried] : spare[head + i - from_work];
      };
      const auto pairs = terms / 2;
      bool ordered = true;
      for (std::uint32_t base = 0; base < pairs; base += 32) {
        const auto i = base + lane;
        Lit joined = kLitInvalid;
        if (i < pairs) {
          joined = intern(b, term(2 * i), term(2 * i + 1));
          spare[tail + i] = joined;
        }
        if (__any_sync(kAll, joined == kLitFalse)) return kLitFalse;
        if (__any_sync(kAll, i < pairs && level(joined) != arrival + 1)) ordered = false;
      }
      odd = terms % 2 ? term(terms - 1) : kLitInvalid;
      next = next_end;
      head = head_end;
      __syncwarp();
      if (!ordered && lane == 0) {
        // A pair that simplified to one of its terms arrives earlier than the others.
        for (auto end = tail; end < tail + pairs; ++end) {
          const Lit joined = spare[end];
          auto at = end;
          for (const auto own = level(joined); at > head && level(spare[at - 1]) > own; --at)
            spare[at] = spare[at - 1];
          spare[at] = joined;
        }
      }
      __syncwarp();
      tail += pairs;
    }
  }
};

// A tree with more leaves than a warp has lanes is built by the whole warp. One lane would look
// up the pairs of a term one after another, a cost that grows with the square of the leaves,
// while the other lanes and every later tree wait for it.
constexpr std::uint32_t kLaneBalanceLeaves = 32;

struct ArrivalTerm {
  Lit lit;
  std::uint32_t level;
};

// Who builds a tree of at most kLocalBalanceLeaves leaves. One lane does everything itself. In
// a team every lane of a warp holds the same terms and takes the same steps; the lanes split
// the hash lookups and one of them adds the new AND.
struct OneLane {
  template <class Probe>
  __device__ bool first(std::uint32_t count, std::uint32_t& at, Lit& hit, Probe probe) const {
    for (auto i = count; i-- > 0;) {
      if (!probe(i, hit)) return false;
      if (hit == kLitInvalid) continue;
      at = i;
      return true;
    }
    return false;
  }

  __device__ Lit add(Build b, Lit x, Lit y) const { return intern(b, x, y); }
};

struct WarpTeam {
  unsigned lane;

  static constexpr unsigned kAll = 0xffffffffu;

  // The highest term below `count` with a hit, unless probe() refuses a higher one.
  template <class Probe>
  __device__ bool first(std::uint32_t count, std::uint32_t& at, Lit& hit, Probe probe) const {
    for (std::uint32_t done = 0; done < count; done += 32) {
      const auto below = done + lane;
      Lit own = kLitInvalid;
      const bool open = below < count && probe(count - 1 - below, own);
      const auto hits = __ballot_sync(kAll, open && own != kLitInvalid);
      const auto closed = __ballot_sync(kAll, !open);
      if (const auto stop = hits | closed) {
        const auto winner = __ffs(stop) - 1;
        if (!((hits >> winner) & 1u)) return false;
        hit = __shfl_sync(kAll, own, winner);
        at = count - 1 - (done + winner);
        return true;
      }
    }
    return false;
  }

  __device__ Lit add(Build b, Lit x, Lit y) const {
    Lit out = kLitInvalid;
    if (lane == 0) out = intern(b, x, y);
    __syncwarp();
    return __shfl_sync(kAll, out, 0);
  }
};

// Builds a tree of at most kLocalBalanceLeaves leaves, by insertion sort. The latest term comes
// first.
template <class Team>
__device__ Lit balance_resolved(Build b, ArrivalTerm* work, std::uint32_t count,
                                bool prefer_sharing, Team team) {
  const auto lookup = [&](Lit x, Lit y) {
    const Lit a = min(x, y), c = max(x, y);
    if (a == 0 || (a ^ 1u) == c) return kLitFalse;
    if (a == 1 || a == c) return c;
    for (auto slot = commit_slot(a, c, b.hash_mask);; slot = (slot + 1) & b.hash_mask) {
      const auto id = Atomic(b.hash[slot]).load(cuda::memory_order_acquire);
      if (!id) return kLitInvalid;
      if (b.first[id] == a && b.second[id] == c) return id << 1;
    }
  };

  for (std::uint32_t i = 1; i < count; ++i) {
    auto position = i;
    const auto leaf = work[i];
    for (; position; --position) {
      const auto before = work[position - 1];
      if (leaf.level == before.level ? leaf.lit <= before.lit : leaf.level < before.level) break;
      work[position] = before;
    }
    work[position] = leaf;
  }
  std::uint32_t unique = 0;
  Lit previous = kLitInvalid;
  for (std::uint32_t i = 0; i < count; ++i) {
    const auto term = work[i];
    if (term.lit == kLitFalse || (term.lit ^ 1u) == previous) return kLitFalse;
    if (term.lit != kLitTrue && term.lit != previous) work[unique++] = term;
    previous = term.lit;
  }
  if (!unique) return kLitTrue;
  count = unique;
  while (count > 1) {
    const auto a = work[--count];
    auto partner = count - 1;
    const auto partner_level = work[partner].level;
    Lit combined = kLitInvalid;
    const auto reuse = [&](Lit lit, std::uint32_t terms, bool sharing) {
      return team.first(terms, partner, combined, [&](std::uint32_t i, Lit& hit) {
        if (!sharing && work[i].level != partner_level) return false;
        hit = lookup(lit, work[i].lit);
        return true;
      });
    };
    bool shared = reuse(a.lit, count, prefer_sharing);
    // A shared pair among the other minimum-level terms keeps the same
    // arrival bound even when the first term has no reusable partner.
    if (!shared && !prefer_sharing && count >= 2 && a.level == partner_level &&
        work[count - 2].level == partner_level) {
      const auto second = work[count - 1];
      shared = reuse(second.lit, count - 1, false);
      if (shared) work[count - 1] = a;
    }
    if (!shared) combined = team.add(b, a.lit, work[partner].lit);
    work[partner] = work[--count];
    bool duplicate = false;
    for (std::uint32_t i = 0; i < count; ++i) duplicate |= work[i].lit == combined;
    if (duplicate) continue;

    // Leave existing terms ahead of a newly formed term at the same level.
    const auto arrival = b.level[combined >> 1];
    auto position = count;
    while (position && work[position - 1].level < arrival) {
      work[position] = work[position - 1];
      --position;
    }
    work[position] = {combined, arrival};
    ++count;
  }
  return work[0].lit;
}

// All dependencies of a tree root are older boundary nodes in the same graph.
// Inlined nodes are private and do not contribute pairs to the rebuilt hash.
struct RebuildBalance {
  Build b;
  BalanceView trees;
  NodeId blocked = 0;
  std::uint32_t checked = 0;  // resolved leaves of a tree for the whole warp

  enum class Step { waiting, done, team };

  __device__ void publish(NodeId root, Lit output) const {
    Atomic(b.mapping[root]).store(output, cuda::memory_order_release);
  }

  // Returns `team` for a tree that the whole warp should try to build.
  __device__ Step operator()(NodeId root) {
    // Retry only the missing dependency until it is ready. The full scan
    // below still acquires each mapping before using its node and level.
    if (blocked) {
      if (Atomic(b.mapping[blocked]).load(cuda::memory_order_relaxed) == kWaiting)
        return Step::waiting;
      blocked = 0;
    }
    if (const auto parent = trees.parents[root]; parent && parent != kLitInvalid)
      return Step::done;
    const auto resolve = [&](Lit lit) {
      const auto id = lit >> 1;
      if (id < b.graph.first_and) return lit;
      const auto mapped = Atomic(b.mapping[id]).load(cuda::memory_order_acquire);
      if (mapped == kWaiting) blocked = id;
      return mapped == kWaiting ? kWaiting : mapped ^ (lit & 1u);
    };
    const auto begin = trees.offsets[root];
    const auto count = trees.offsets[root + 1] - begin;
    if (count > kLaneBalanceLeaves) return Step::team;
    Lit output;
    if (!count) {
      const auto left = resolve(b.graph.fanin0[root]), right = resolve(b.graph.fanin1[root]);
      if (left == kWaiting || right == kWaiting) return Step::waiting;
      output = intern(b, left, right);
    } else {
      ArrivalTerm work[kLaneBalanceLeaves];
      for (std::uint32_t i = 0; i < count; ++i) {
        const auto lit = resolve(trees.leaves[begin + i]);
        if (lit == kWaiting) return Step::waiting;
        work[i] = {lit, b.level[lit >> 1]};
      }
      output = balance_resolved(b, work, count, trees.prefer_sharing, OneLane{});
    }
    publish(root, output);
    return Step::done;
  }
};

// Each warp claims a consecutive group of nodes, as in warp_traverse. Its lanes work on their
// own roots until some reach a tree for the whole warp, which they then build one by one.
__global__ void rebuild_balance(Build b, BalanceView trees) {
  constexpr unsigned width = 32, all = 0xffffffffu;
  const auto count = b.graph.node_count - b.graph.first_and;
  const auto groups = count / width + (count % width != 0);
  const auto lane = threadIdx.x % width;
  using Step = RebuildBalance::Step;
  for (;;) {
    unsigned group = 0;
    if (lane == 0) group = atomicAdd(b.state->next_tile, 1u);
    group = __shfl_sync(all, group, 0);
    if (group >= groups) return;
    const auto offset = group * width + lane;
    const NodeId root = b.graph.first_and + offset;
    RebuildBalance rebuild{b, trees};
    auto step = offset < count ? Step::waiting : Step::done;
    do {
      if (step != Step::done) step = rebuild(root);
      for (auto team = __ballot_sync(all, step == Step::team); team; team &= team - 1) {
        const auto owner = __ffs(team) - 1;
        const auto tree = __shfl_sync(all, root, owner);
        const auto begin = trees.offsets[tree];
        const auto leaves = trees.offsets[tree + 1] - begin;
        auto checked = __shfl_sync(all, rebuild.checked, owner);
        NodeId blocked = 0;
        const WideBalance builder{b, lane};
        const bool ready = builder.resolve(trees.leaves + begin, trees.work + begin, leaves,
                                           checked, blocked);
        // The leaves of this root are resolved, so their words are free for the sort.
        Lit output = kWaiting;
        if (ready && leaves > kLocalBalanceLeaves) {
          output = builder.build(trees.work + begin, trees.leaves + begin, leaves);
        } else if (ready) {
          ArrivalTerm work[kLocalBalanceLeaves];
          for (std::uint32_t i = 0; i < leaves; ++i) {
            const auto lit = trees.work[begin + i];
            work[i] = {lit, b.level[lit >> 1]};
          }
          output = balance_resolved(b, work, leaves, trees.prefer_sharing, WarpTeam{lane});
        }
        if (lane != static_cast<unsigned>(owner)) continue;
        rebuild.checked = checked;
        rebuild.blocked = blocked;
        step = ready ? Step::done : Step::waiting;
        if (ready) rebuild.publish(root, output);
      }
    } while (__any_sync(all, step != Step::done));
  }
}

struct Rebuild {
  Build b;
  DepthRetry retry;
  unsigned pass;

  template <bool Ready>
  __device__ Lit resolve(Lit lit, NodeId root) const {
    const auto id = lit >> 1;
    if (id < b.graph.first_and) return lit;
    if constexpr (Ready) return b.mapping[id] ^ (lit & 1u);
    const auto value = Atomic(b.mapping[id]).load(cuda::memory_order_acquire);
    if (value != kWaiting) return value ^ (lit & 1u);
    // Only a forward reference or an already parked dependency can start a
    // parked chain. An SOP cover has only older cut leaves, so by induction
    // no root parks and prepare_ready never allocates edges for those records.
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
    if ((retry == DepthRetry::budget || retry == DepthRetry::prune) &&
        b.dense[root] == kBudgetRejected) return nullptr;
    if (retry == DepthRetry::non_deepening && rep->match.level > b.analysis.level[root]) return nullptr;
    return rep;
  }

  template <bool Ready = false>
  __device__ bool build(NodeId root) const {
    auto output = Atomic(b.mapping[root]);
    if (!Ready && pass && output.load(cuda::memory_order_relaxed) != kWaiting) return true;

    const auto* rep = chosen(root);
    Lit out;
    if (rep) {
      Lit local[rwr::kMaxSubgraphNodes]{};
      const auto local_or = [&](Lit raw, Lit mapped) {
        const auto id = raw >> 1;
        return id < b.graph.node_count ? mapped : local[id - b.graph.node_count] ^ (raw & 1u);
      };
      if constexpr (Ready) {
        const auto operand = [&](Lit raw) {
          return local_or(raw, (raw >> 1) < b.graph.node_count ? resolve<true>(raw, root) : raw);
        };
        for (std::uint32_t i = 0; i < rep->and_count; ++i) {
          local[i] = intern(b, operand(rep->ands[2 * i]), operand(rep->ands[2 * i + 1]));
        }
        out = operand(rep->output);
      } else {
        Lit left[rwr::kMaxSubgraphNodes], right[rwr::kMaxSubgraphNodes];
        // Check every external operand before a blocked root can intern anything.
        const auto external = [&](Lit lit) {
          return (lit >> 1) < b.graph.node_count ? resolve<false>(lit, root) : lit;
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
        for (std::uint32_t i = 0; i < rep->and_count; ++i) {
          local[i] = intern(b, local_or(rep->ands[2 * i], left[i]),
                            local_or(rep->ands[2 * i + 1], right[i]));
        }
        out = local_or(rep->output, out);
      }
      // The users of the root now read this node.
      if (b.info) add_info(b.info + (out >> 1), kInfoTarget);
      atomicAdd(&b.state->result.committed, 1u);
      cuda::atomic_ref<std::int64_t, cuda::thread_scope_device>(b.state->result.gain)
          .fetch_add(rep->match.gain, cuda::memory_order_relaxed);
    } else {
      const auto a = resolve<Ready>(b.graph.fanin0[root], root);
      const auto c = resolve<Ready>(b.graph.fanin1[root], root);
      if constexpr (!Ready) {
        if (a == kParked || c == kParked) return park(root);
        if (a == kWaiting || c == kWaiting) return false;
      }
      out = intern(b, a, c);
      // The node this old node was rebuilt as, unless the AND folded away.
      const Lit lo = min(a, c), hi = max(a, c);
      if (b.info && lo > 1 && lo != hi && (lo ^ 1u) != hi)
        add_info(b.info + (out >> 1), b.info_word(root));
    }
    output.store(out, cuda::memory_order_release);
    return true;
  }

  __device__ bool operator()(NodeId root) const { return build(root); }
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

__device__ void enqueue(State& state, Ready ready, NodeId node) {
  const auto slot = atomicAdd(&state.ready_write, 1u);
  Atomic(ready.tasks[slot]).store(node, cuda::memory_order_release);
}

// Build fanout lists only for edges that the ordered passes could not resolve.
// The parked check excludes ancestor-only covers even when they duplicate logic.
__global__ void prepare_ready(Build b, Ready ready, DepthRetry retry) {
  const auto i = thread_index();
  const auto root = b.graph.first_and + i;
  if (!b.state->parked[kBuildPasses - 1] || i >= ready.ands || b.mapping[root] != kWaiting)
    return;
  std::uint32_t count = 0;
  const auto link = [&](Lit lit, std::uint32_t edge) {
    const auto id = lit >> 1;
    if (id < b.graph.first_and || id >= b.graph.node_count || b.mapping[id] != kWaiting) return;
    ready.links[edge] = atomicExch(ready.heads + id, edge + 1);
    ++count;
  };
  const auto* rep = Rebuild{b, retry, kBuildPasses - 1}.chosen(root);
  if (rep) {
    const auto width = 2 * rep->and_count + 1;
    const auto begin = atomicAdd(&b.state->edge_tail, width);
    // Disjoint selected MFFCs bound the total number of local ANDs by ands.
    if (begin + width > ready.record_edges) {
      atomicExch(&b.state->result.overflow, 1u);
      return;
    }
    if (ready.cycle_offsets) ready.cycle_offsets[root] = begin + 1;
    for (unsigned e = 0; e < width; ++e) {
      const auto edge = 2 * ready.ands + begin + e;
      ready.users[begin + e] = root;
      link(e + 1 == width ? rep->output : rep->ands[e], edge);
    }
  } else {
    if (ready.cycle_offsets) ready.cycle_offsets[root] = 0;
    link(b.graph.fanin0[root], 2 * i);
    link(b.graph.fanin1[root], 2 * i + 1);
  }
  // A sole unresolved predecessor can transfer directly without an RMW.
  ready.dependencies[root] = count == 1 ? kWaiting : count;
  if (count == 0) {
    atomicAdd(&b.state->active, 1u);
    enqueue(*b.state, ready, root);
  }
}

__global__ void finish_ready(Build b, Ready ready, DepthRetry retry) {
  if (!b.state->parked[kBuildPasses - 1] ||
      Atomic(b.state->result.overflow).load(cuda::memory_order_relaxed)) return;
  const Rebuild step{b, retry, kBuildPasses - 1};
  auto active = Atomic(b.state->active);  // Queued and running tasks.
  auto ticket = kWaiting;
  NodeId root = 0;
  for (;;) {
    if (root == 0) {
      if (!active.load(cuda::memory_order_relaxed)) return;
      if (ticket == kWaiting) ticket = atomicAdd(&b.state->ready_read, 1u);
      if (ticket >= ready.ands) return;
      root = Atomic(ready.tasks[ticket]).load(cuda::memory_order_acquire);
    }
    if (__all_sync(__activemask(), root == 0)) __nanosleep(256);
    if (root == 0) continue;
    ticket = kWaiting;
    NodeId next = 0;
    // The counter decrements and task publication carry all fanin mappings.
    step.build<true>(root);
    for (auto e = ready.heads[root]; e;) {
      const auto edge = e - 1;
      const auto user = edge < 2 * ready.ands ? b.graph.first_and + edge / 2
                                              : ready.users[edge - 2 * ready.ands];
      auto deps = Atomic(ready.dependencies[user]);
      if (deps.load(cuda::memory_order_relaxed) == kWaiting ||
          deps.fetch_sub(1, cuda::memory_order_acq_rel) == 1) {
        // Keep one ready successor on this worker, especially on narrow chains.
        if (!next) {
          next = user;
        } else {
          active.fetch_add(1, cuda::memory_order_relaxed);
          enqueue(*b.state, ready, user);
        }
      }
      e = ready.links[edge];
    }
    if (!next) active.fetch_sub(1, cuda::memory_order_acq_rel);
    root = next;
  }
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

template <bool ForwardSeeds>
__global__ void list_unresolved(Build b, DepthRetry retry) {
  const auto node = b.graph.first_and + thread_index();
  if (!b.state->parked[kBuildPasses - 1] || node >= b.graph.node_count ||
      b.mapping[node] != kWaiting) return;
  if constexpr (ForwardSeeds) {
    // Every cycle has an edge that goes forward in old topological order.
    const auto* rep = Rebuild{b, retry, kBuildPasses - 1}.chosen(node);
    if (!rep) return;
    const auto forward = [&](Lit lit) {
      const auto id = lit >> 1;
      return id >= node && id < b.graph.node_count && b.mapping[id] == kWaiting;
    };
    bool seed = forward(rep->output);
    for (unsigned edge = 0; !seed && edge < 2 * rep->and_count; ++edge)
      seed = forward(rep->ands[edge]);
    if (!seed) return;
  }
  const auto component = component_of(b.parent, node);
  b.next_member[node] = atomicExch(b.component_head + component, node);
}

// The reverse queue is drained. Its edge storage now holds outgoing children
// so serial cycle recovery only visits unresolved edges.
__global__ void prepare_cycle_edges(Build b, Ready ready, DepthRetry retry) {
  const auto i = thread_index();
  const auto root = b.graph.first_and + i;
  if (!b.state->parked[kBuildPasses - 1] || b.state->result.overflow ||
      i >= ready.ands || b.mapping[root] != kWaiting) return;
  // The first ready drain only changes mappings and build data, leaving chosen() stable.
  const auto* rep = Rebuild{b, retry, kBuildPasses - 1}.chosen(root);
  const auto slot = ready.cycle_offsets ? ready.cycle_offsets[root] : 0u;
  const auto tail = b.state->edge_tail;
  if (!ready.cycle_offsets || (rep != nullptr) != (slot != 0) ||
      (rep && (rep->and_count > rwr::kMaxSubgraphNodes || slot > tail ||
               2 * rep->and_count + 1 > tail - (slot - 1)))) {
    atomicAdd(&b.state->result.unresolved, 1u);
    return;
  }
  const auto child = [&](Lit lit) -> NodeId {
    const auto id = lit >> 1;
    return id >= b.graph.first_and && id < b.graph.node_count && b.mapping[id] == kWaiting ? id : 0;
  };
  ready.links[2 * i] = child(b.graph.fanin0[root]);
  ready.links[2 * i + 1] = child(b.graph.fanin1[root]);
  // A zero descriptor restores the original fanins.
  auto& descriptor = ready.dependencies[root];
  descriptor = 0;
  if (rep) {
    const auto begin = 2 * ready.ands + slot - 1;
    auto end = begin;
    const auto append = [&](Lit lit) {
      if (const auto id = child(lit)) ready.links[end++] = id;
    };
    for (unsigned edge = 0; edge < 2 * rep->and_count; ++edge) append(rep->ands[edge]);
    append(rep->output);
    const auto count = end - begin;
    // Old-node IDs come from literals, leaving their high bit free.
    descriptor = count == 1 ? kSingleCycleChild | ready.links[begin] : count + 1;
  }
}

// The DFS rewinds to a chosen root on each cycle and restores its fanins.
// For large batches, mark completed visits and leave rebuilding to the queue.
template <bool RebuildNodes>
__global__ void finish_unresolved(Build b, DepthRetry retry, Ready ready) {
  constexpr auto completed = kWaiting - 1;
  const auto component = b.graph.first_and + thread_index();
  if (!b.state->parked[kBuildPasses - 1] || component >= b.graph.node_count) return;
  if constexpr (!RebuildNodes) {
    if (b.state->result.overflow ||
        Atomic(b.state->result.unresolved).load(cuda::memory_order_relaxed)) return;
  }
  const Rebuild step{b, retry, kBuildPasses - 1};
  const auto chosen = [&](NodeId node) {
    if constexpr (RebuildNodes) return step.chosen(node) != nullptr;
    return ready.dependencies[node] != 0;
  };
  unsigned dropped = 0;
  for (NodeId root = b.component_head[component]; root; root = b.next_member[root]) {
    if constexpr (RebuildNodes) {
      if (b.mapping[root] != kWaiting) continue;
    } else {
      if (b.next_edge[root] == completed) continue;
    }
    b.parent[root] = 0;
    b.next_edge[root] = 0;
    std::uint32_t edge = 0;
    for (NodeId node = root; node;) {
      const ReplacementRecord* rep = nullptr;
      std::uint32_t begin = 0, edge_count = 2;
      NodeId single_child = 0;
      if constexpr (RebuildNodes) {
        rep = step.chosen(node);
        if (rep) edge_count = 2 * rep->and_count + 1;
      } else {
        const auto descriptor = ready.dependencies[node];
        if (descriptor & kSingleCycleChild) {
          single_child = descriptor & ~kSingleCycleChild;
          edge_count = 1;
        } else if (descriptor) {
          begin = 2 * ready.ands + ready.cycle_offsets[node] - 1;
          edge_count = descriptor - 1;
        } else {
          begin = 2 * (node - b.graph.first_and);
        }
      }
      NodeId child = 0;
      for (; edge < edge_count; ++edge) {
        if constexpr (RebuildNodes) {
          const Lit lit = rep ? (edge + 1 == edge_count ? rep->output : rep->ands[edge]) :
                                (edge ? b.graph.fanin1[node] : b.graph.fanin0[node]);
          const auto id = lit >> 1;
          if (id < b.graph.first_and || id >= b.graph.node_count || b.mapping[id] != kWaiting)
            continue;
          child = id;
        } else {
          const auto id = single_child ? single_child : ready.links[begin + edge];
          if (!id || b.next_edge[id] == completed) continue;
          child = id;
        }
        break;
      }
      if (!child) {
        if constexpr (RebuildNodes) {
          if (!step(node) || b.mapping[node] == kWaiting) {
            atomicAdd(&b.state->result.unresolved, 1u);
            return;
          }
        }
        b.next_edge[node] = RebuildNodes ? kWaiting : completed;
        node = b.parent[node];
        if (node) edge = b.next_edge[node];
        continue;
      }
      if (b.next_edge[child] == kWaiting) {
        b.next_edge[node] = edge + 1;
        b.parent[child] = node;
        b.next_edge[child] = 0;
        node = child;
      } else {
        // Rewind the open path to the last replaced root on the cycle.
        NodeId drop = node;
        while (drop != child && !chosen(drop)) drop = b.parent[drop];
        if (!chosen(drop)) {
          atomicAdd(&b.state->result.unresolved, 1u);
          return;
        }
        while (node != drop) {
          b.next_edge[node] = kWaiting;
          node = b.parent[node];
        }
        b.next_edge[drop] = 0;
        b.parked_at[drop] = kWaiting;
        if constexpr (!RebuildNodes) ready.dependencies[drop] = 0;
        ++dropped;
      }
      edge = 0;
    }
  }
  if (dropped) atomicAdd(&b.state->result.dropped, dropped);
}

// Restored fanins change the waiting edges. Reuse the buffers for the new DAG.
__global__ void reset_ready(Build b, Ready ready) {
  const auto i = thread_index();
  if (!b.state->result.dropped || b.state->result.unresolved) {
    if (i == 0) b.state->parked[kBuildPasses - 1] = 0;
    return;
  }
  if (i == 0) {
    b.state->edge_tail = b.state->ready_read = b.state->ready_write = b.state->active = 0;
  }
  if (i < b.graph.node_count) ready.heads[i] = 0;
  if (i < ready.ands) ready.tasks[i] = 0;
}

__global__ void validate_ready(Build b) {
  const auto root = b.graph.first_and + thread_index();
  if (b.state->result.winners && root < b.graph.node_count && b.mapping[root] == kWaiting)
    atomicExch(&b.state->result.unresolved, 1u);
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

// A node outside every PO cone eventually loses all fanout in the rebuilt DAG.
// Peel just those nodes and use dense as an intrusive stack until the scan.
__global__ void peel_dead(Build b) {
  const auto seed = b.graph.first_and + thread_index();
  if (!*b.selected.count || b.state->result.unresolved || b.state->result.depth > b.bound ||
      seed >= b.state->allocated || b.first[seed] == kLitInvalid || b.live[seed] ||
      atomicCAS(b.pending + seed, 0u, kWaiting) != 0u) return;

  NodeId stack = 0;
  for (NodeId node = seed;;) {
    const auto remove_use = [&](NodeId id) {
      if (id < b.graph.first_and || b.live[id]) return;
      if (atomicSub(b.pending + id, 1u) == 1u && atomicCAS(b.pending + id, 0u, kWaiting) == 0u) {
        b.dense[id] = stack;
        stack = id;
      }
    };
    remove_use(b.first[node] >> 1);
    remove_use(b.second[node] >> 1);
    if (!stack) return;
    node = stack;
    stack = b.dense[node];
  }
}

__global__ void flag_retained(Build b) {
  const auto node = b.graph.first_and + thread_index();
  if (!*b.selected.count || b.state->result.unresolved || b.state->result.depth > b.bound ||
      node >= b.state->allocated) return;
  b.live[node] = b.first[node] != kLitInvalid && b.pending[node] != kWaiting;
}

__global__ void compact(Build b, Lit* first, Lit* second, Lit* pos, std::uint32_t* info,
                        bool counted) {
  if (!*b.selected.count || b.state->result.unresolved || b.state->result.depth > b.bound) return;
  const auto i = thread_index();
  const auto translate = [&](Lit lit) {
    const NodeId id = lit >> 1;
    return id < b.graph.first_and ? lit : ((b.graph.first_and + b.dense[id]) << 1) ^ (lit & 1u);
  };
  if (i < b.graph.first_and) {
    first[i] = 0;
    second[i] = 0;
    if (info) info[i] = b.info_word(i) | (b.info[i] & kInfoTarget);
  } else if (i < b.state->allocated && b.live[i]) {
    const NodeId id = b.graph.first_and + b.dense[i];
    const Lit a = translate(b.first[i]), c = translate(b.second[i]);
    first[id] = min(a, c);
    second[id] = max(a, c);
    if (info) info[id] = b.info[i];
  }
  if (i < b.graph.po_count) pos[i] = translate(output_lit(b, i));
  if (i == 0 && !counted) {
    const auto last = b.capacity - 1;
    b.state->result.nodes = b.graph.first_and + b.dense[last] + b.live[last];
  }
}

// Numbering by root (see commit_device): per new AND, the lowest old node rebuilt as it;
// the live ANDs go by (level, that node).
__global__ void clear_root_keys(Build b, std::uint32_t* key) {
  const auto i = thread_index();
  if (i < b.capacity - b.graph.first_and) key[i] = ~0u;
}

__global__ void key_by_root(Build b, std::uint32_t* key) {
  const NodeId root = b.graph.first_and + thread_index();
  if (!*b.selected.count || b.state->result.unresolved || root >= b.graph.node_count) return;
  const auto mapped = b.mapping[root];
  if (mapped == kWaiting || (mapped >> 1) < b.graph.first_and) return;
  atomicMin(key + (mapped >> 1) - b.graph.first_and, root);
}

// `dense` holds the allocation rank of each live AND here.
__global__ void list_root_keys(Build b, const std::uint32_t* key, unsigned long long* sort_keys) {
  const NodeId node = b.graph.first_and + thread_index();
  if (!*b.selected.count || b.state->result.unresolved || b.state->result.depth > b.bound ||
      node >= b.state->allocated || !b.live[node]) return;
  const auto root = key[node - b.graph.first_and];
  // Every new AND is some old node's image; one that is not has no place in the order.
  if (root == ~0u) atomicExch(&b.state->result.unresolved, 1u);
  sort_keys[b.dense[node]] = (static_cast<unsigned long long>(b.level[node]) << 32) | root;
}

__global__ void rank_roots(Build b, const unsigned long long* sorted, std::uint32_t live,
                           std::uint32_t* rank) {
  // An AND without a root left its key at ~0 and marked the commit unresolved.
  if (b.state->result.unresolved) return;
  const auto i = thread_index();
  if (i < live) rank[static_cast<std::uint32_t>(sorted[i])] = i;
}

__global__ void place_by_root(Build b, const std::uint32_t* key, const std::uint32_t* rank) {
  const NodeId node = b.graph.first_and + thread_index();
  if (!*b.selected.count || b.state->result.unresolved || b.state->result.depth > b.bound ||
      node >= b.state->allocated || !b.live[node]) return;
  b.dense[node] = rank[key[node - b.graph.first_and]];
}

Status compact_graph(Build b, WordBuffer& scan, WordBuffer& output, AigView& view,
                     CommitResult& result, std::uint32_t* info = nullptr,
                     bool root_order = false) {
  std::size_t bytes = 0;
  if (root_order) {
    // The rank of each live AND by allocation, then the same ANDs sorted by (level, lowest
    // root). The pending counts (one word per new node), the hash (two) and the parents
    // (one per old node) are free by now.
    auto* key = b.pending + b.graph.first_and;
    // The hash has a spare word for the alignment of 64-bit keys.
    auto* sort_in = reinterpret_cast<unsigned long long*>(
        b.hash + (reinterpret_cast<std::uintptr_t>(b.hash) % 8 ? 1 : 0));
    auto* rank = b.parent;
    const auto new_ands = b.capacity - b.graph.first_and;
    clear_root_keys<<<blocks(new_ands), kBlockSize>>>(b, key);
    key_by_root<<<blocks(b.graph.node_count - b.graph.first_and), kBlockSize>>>(b, key);
    std::size_t scan_bytes = 0, sort_bytes = 0;
    if (auto status = check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, b.live, b.dense,
                                                          b.capacity), "size GPU compaction");
        !status) return status;
    unsigned long long* none = nullptr;
    if (auto status = check(cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, none, none,
                                                           new_ands), "size root order");
        !status) return status;
    // The sorted keys, then the scan or sort workspace on a 256-byte boundary.
    constexpr std::size_t kAlign = 64;  // words
    const std::size_t sorted_words = (2 * std::size_t{new_ands} + kAlign - 1) / kAlign * kAlign;
    const auto temp_bytes = std::max(scan_bytes, sort_bytes);
    if (auto status = scan.reserve(sorted_words + (temp_bytes + 3) / 4); !status) return status;
    auto* sorted = reinterpret_cast<unsigned long long*>(scan.data());
    void* temp = scan.data() + sorted_words;
    if (auto status = check(cub::DeviceScan::ExclusiveSum(temp, scan_bytes, b.live, b.dense,
                                                          b.capacity), "scan live GPU nodes");
        !status) return status;
    // The number of live ANDs, as the plain compaction counts them.
    std::uint32_t tail[2] = {};
    if (auto status = copy_and_wait(tail, b.dense + b.capacity - 1, sizeof(tail[0]),
                                    cudaMemcpyDeviceToHost, nullptr); !status) return status;
    if (auto status = copy_and_wait(tail + 1, b.live + b.capacity - 1, sizeof(tail[1]),
                                    cudaMemcpyDeviceToHost, nullptr); !status) return status;
    const auto live = tail[0] + tail[1];
    list_root_keys<<<blocks(new_ands), kBlockSize>>>(b, key, sort_in);
    std::uint32_t max_level = 0;
    if (auto status = copy_and_wait(&max_level, &b.state->result.depth, sizeof(max_level),
                                    cudaMemcpyDeviceToHost, nullptr); !status) return status;
    // An over-depth rebuild skips writing the sort keys.
    if (max_level > b.bound) return std::unexpected("GPU root order exceeds depth bound");
    const int end_bit = 32 + std::bit_width(max_level);
    if (auto status = check(cub::DeviceRadixSort::SortKeys(temp, sort_bytes, sort_in, sorted,
                                                           live, 0, end_bit), "sort root order");
        !status) return status;
    if (live) rank_roots<<<blocks(live), kBlockSize>>>(b, sorted, live, rank);
    place_by_root<<<blocks(new_ands), kBlockSize>>>(b, key, rank);
    const std::uint32_t nodes = b.graph.first_and + live;
    if (auto status = check(cudaMemcpyAsync(&b.state->result.nodes, &nodes, sizeof(nodes),
                                            cudaMemcpyHostToDevice), "count root order");
        !status) return status;
  } else {
    if (auto status = check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, b.live, b.dense, b.capacity),
                            "size GPU compaction"); !status) return status;
    if (auto status = scan.reserve((bytes + sizeof(*b.dense) - 1) / sizeof(*b.dense)); !status)
      return status;
    if (auto status = check(cub::DeviceScan::ExclusiveSum(scan.data(), bytes, b.live, b.dense, b.capacity),
                            "scan live GPU nodes"); !status) return status;
  }

  auto* first = output.data();
  auto* second = first + b.capacity;
  auto* pos = second + b.capacity;
  const auto grid = blocks(std::max(b.capacity, b.graph.po_count));
  compact<<<grid, kBlockSize>>>(b, first, second, pos, info, root_order);
  if (auto status = check(cudaGetLastError(), "GPU compact"); !status) return status;
  if (auto status = copy_and_wait(&result, &b.state->result, sizeof(result),
                                  cudaMemcpyDeviceToHost, nullptr); !status) return status;
  if (result.overflow) return std::unexpected("GPU commit exceeded rebuild capacity");
  view = {first, second, pos, result.nodes, b.graph.first_and, b.graph.po_count};
  return {};
}

#include "deep_commit.cuh"

// Return both bounds in the same transfer. Each winner needs two edges
// per inserted AND and one for the output, even if it inserts no ANDs.
struct InsertionCount {
  unsigned long long ands;
  std::uint32_t winners;
};
__global__ void count_new_ands(SelectedView selected, InsertionCount* total) {
  std::uint64_t sum = 0;
  const auto winners = *selected.count;
  for (std::uint32_t i = thread_index(); i < winners; i += gridDim.x * blockDim.x)
    sum += selected.records[i].and_count;
  if (thread_index() == 0) total->winners = winners;
  if (sum) atomicAdd(&total->ands, static_cast<unsigned long long>(sum));
}

}  // namespace

Status commit_device(AigView g, AnalysisView a, SelectedView selected, std::uint32_t old_depth,
                     std::uint32_t max_depth, DepthRetry retry, WordBuffer& scratch,
                     WordBuffer& scan, WordBuffer& output, AigView& view, CommitResult& result,
                     RankedCommit* ranked, const BalanceView* balance,
                     FollowupInfo followup, bool root_order) {
  if (root_order && (balance || followup.storage))
    return std::unexpected("GPU commit orders by root only for merges");
  if (!selected.count ||
      (!balance && (!selected.candidate_count ||
                    (g.node_count > g.first_and && (!selected.records || !selected.winner_by_root))))) {
    return std::unexpected("GPU commit requires a device selection");
  }
  if (balance && (!balance->parents || !balance->offsets || !balance->leaves ||
                  !balance->work || retry != DepthRetry::none || followup.storage))
    return std::unexpected("GPU balance requires complete trees and a full rebuild");
  if (followup.storage && !a.fanout)
    return std::unexpected("GPU follow-up words require fanout counts");
  // A local AND costs one unit of MFFC, and selected MFFCs are disjoint.
  const auto ands = g.node_count - g.first_and;
  if (!balance && ands > (std::numeric_limits<std::uint32_t>::max() - 1) / 5) {
    return std::unexpected("GPU commit exceeds dependency index capacity");
  }
  if (!balance && selected.added_ands != ~0u &&
      std::uint64_t{g.node_count} + selected.added_ands >= kLitInvalid / 2) {
    return std::unexpected("GPU commit exceeds node capacity");
  }
  // Every old AND is rebuilt at most once and every winner adds its own ANDs, so the
  // winners' total bounds what a rebuild inserts on top of the old ANDs.
  auto max_new_ands = selected.max_new_ands;
  auto max_winners = ands;
  if (!balance && selected.added_ands == ~0u && max_new_ands == ~0u) {
    if (!selected.records) {
      max_new_ands = 0;
    } else {
      if (auto status = scan.reserve(sizeof(InsertionCount) / sizeof(std::uint32_t)); !status)
        return status;
      auto* total = reinterpret_cast<InsertionCount*>(scan.data());
      if (auto status = check(cudaMemsetAsync(total, 0, sizeof(*total)), "clear GPU commit insertions");
          !status) return status;
      count_new_ands<<<std::min(blocks(ands), 1024u), kBlockSize>>>(selected, total);
      if (auto status = check(cudaGetLastError(), "count GPU commit insertions"); !status)
        return status;
      InsertionCount inserted{};
      if (auto status = copy_and_wait(&inserted, total, sizeof(inserted), cudaMemcpyDeviceToHost, nullptr);
          !status) return status;
      max_new_ands = static_cast<std::uint32_t>(std::min<std::uint64_t>(inserted.ands, ands));
      max_winners = std::min(ands, inserted.winners);
    }
  }
  const NodeId capacity = balance ? g.node_count
      : selected.added_ands != ~0u ? g.node_count + selected.added_ands
                                   : g.node_count + std::min(ands, max_new_ands);
  const auto hash_size = std::bit_ceil(2 * std::size_t{capacity - g.first_and} + 1);
  constexpr std::size_t state_words = sizeof(State) / sizeof(std::uint32_t);
  static_assert(sizeof(State) % sizeof(std::uint32_t) == 0);
  // An ordered balance tree needs only the old-to-new mapping. The other
  // six arrays handle replacement dependencies, cycles and depth retries.
  const auto old_words = (balance ? 1 : 7) * std::size_t{g.node_count};
  // One spare word lets the raw fanin slots hold aligned 64-bit links.
  const auto build_words = state_words + old_words +
                           (followup.storage ? 7 : 6) * std::size_t{capacity} + hash_size + 1;
  // Original fanins use two links per AND. Only record edges need both
  // a user and a link. Each drain sees a subset of the winners. Programs
  // duplicating more than the original ANDs (SOP covers) only reference
  // ancestors, so the ordered build resolves them before this queue.
  const auto record_edges = 2 * std::min(ands, capacity - g.node_count) + max_winners;
  const auto ready_words = balance ? 0 : 2 * (std::size_t{ands} + record_edges);
  // A graph whose levels had to be ranked would stall the tile rebuild too.
  // The parallel level guesses starting at parent must stop before next_edge.
  const bool use_parallel = !balance && ranked && ranked->enabled && a.level && a.rev_level &&
                            capacity <= 3 * std::size_t{g.node_count};
  // The parallel commit does not use the ready queue. It is added to the scratch only when
  // the commit falls back to the ordered rebuild.
  bool with_ready = ready_words && !use_parallel;
  // The compaction scan still uses its own small workspace.
  // Nothing in the scratch outlives a commit, so growing may free it first.
  if (auto status = scratch.reserve_released(build_words + (with_ready ? ready_words : 0)); !status)
    return status;
  // The output slot holds no live graph, so a smaller buffer is freed before it grows.
  if (auto status = output.reserve_released(2 * std::size_t{capacity} + g.po_count); !status)
    return status;
  if (followup.storage) {
    if (auto status = followup.storage->reserve_released(capacity); !status) return status;
  }
  Build b{};
  const auto bind = [&] {
    auto* state = reinterpret_cast<State*>(scratch.data());
    auto* mapping = scratch.data() + state_words;
    const auto side = [&](unsigned i) {
      return balance ? nullptr : mapping + std::size_t{i} * g.node_count;
    };
    auto* first = mapping + old_words;
    auto* second = first + capacity;
    auto* level = second + capacity;
    auto* pending = level + capacity;
    auto* live = pending + capacity;
    auto* dense = live + capacity;
    auto* hash = dense + capacity;
    b = Build{g, a, selected, state, mapping, side(1), side(2), side(3), side(4), side(5), side(6),
              first, second, level, pending, live, dense,
              hash, hash_size - 1, capacity, max_depth,
              followup.storage ? hash + hash_size + 1 : nullptr, followup.found};
  };
  bind();
  const auto tiles = tile_blocks(g.node_count - g.first_and);
  if (retry == DepthRetry::prune && (!ranked || !ranked->has_pruned))
    return std::unexpected("GPU pruning requires a mask for the current graph");
  const auto prepare = [&](bool parallel) -> Status {
    if (auto status = check(cudaMemsetAsync(b.hash, 0, hash_size * sizeof(*b.hash)),
                            "clear commit hash"); !status) return status;
    if (parallel) {
      if (auto status = check(cudaMemsetAsync(b.live, 0, capacity * sizeof(*b.live)),
                              "clear live flags"); !status) return status;
    }
    // The host reads the record after this kernel. Zero it here so a field
    // with no device reader is still defined when it is copied back.
    if (auto status = check(cudaMemsetAsync(b.state, 0, sizeof(State)),
                            "clear commit state"); !status) return status;
    // A node without a word is new.
    if (b.info) {
      if (auto status = check(cudaMemsetAsync(b.info, 0, capacity * sizeof(*b.info)),
                              "clear follow-up words"); !status) return status;
    }
    initialize<<<blocks(capacity), kBlockSize>>>(b, parallel, old_depth);
    if (retry == DepthRetry::prune)
      return check(cudaMemcpyAsync(b.dense, ranked->pruned.data(),
                                   std::size_t{g.node_count} * sizeof(std::uint32_t),
                                   cudaMemcpyDeviceToDevice), "copy depth repair");
    if (retry != DepthRetry::budget || !ands) return {};
    if (use_parallel) {
      bool settled = false;
      if (auto status = rank_budget(b, settled); !status) return status;
      if (settled) return {};
    }
    initialize_budget<<<blocks(ands), kBlockSize>>>(b);
    count_budget_dependencies<<<blocks(ands), kBlockSize>>>(b);
    assign_budget<<<tiles, kBlockSize>>>(b);
    return {};
  };
  if (auto status = prepare(use_parallel); !status) return status;
  if (use_parallel) {
    bool uphill = false;
    const auto attempt = [&](bool drop_uphill_winners) {
      return parallel_commit(b, retry, *ranked, scan, output, view, result, drop_uphill_winners,
                             uphill, followup.storage, root_order);
    };
    auto done = attempt(false);
    if (done && !*done && uphill) {
      // Without the uphill replacements the batch is acyclic by construction.
      if (auto status = prepare(true); !status) return status;
      auto again = attempt(true);
      done.swap(again);
    }
    if (!done) return std::unexpected(done.error());
    if (*done) return {};
    if (ready_words) {
      // The ordered rebuild starts over below, so only the buffer has to grow.
      if (auto status = scratch.reserve_released(build_words + ready_words); !status) return status;
      with_ready = true;
      bind();
    }
    if (auto status = prepare(false); !status) return status;
  }
  const auto finalize = [&]() -> Status {
    // The ordered rebuild is done using live for dependency counts. The scan
    // reads every flag, including the unused tail and the no-winner case.
    if (auto status = check(cudaMemsetAsync(b.live, 0, capacity * sizeof(*b.live)),
                            "clear live flags"); !status) return status;
    prepare_compact<<<1, 1>>>(b);
    if (g.po_count) mark_outputs<<<blocks(g.po_count), kBlockSize>>>(b);
    if (capacity > g.first_and) {
      const auto width = blocks(capacity - g.first_and);
      peel_dead<<<width, kBlockSize>>>(b);
      flag_retained<<<width, kBlockSize>>>(b);
    }
    if (auto status = compact_graph(b, scan, output, view, result,
                                    b.info ? followup.storage->data() : nullptr, root_order);
        !status)
      return status;
    result.has_info = b.info && result.winners && !result.unresolved && result.depth <= max_depth;
    return Status{};
  };
  if (balance) {
    // Extra tree builders help small, deep graphs. On shallow graphs
    // they tend to wait for mappings of earlier tiles.
    const auto grid = ands < (1u << 18) && old_depth > 32
                          ? std::clamp(blocks(ands), 1u, 512u)
                          : scaled_tile_blocks(ands);
    rebuild_balance<<<grid, kBlockSize>>>(b, *balance);
    return finalize();
  }
  for (unsigned pass = 0; pass < kBuildPasses; ++pass) {
    rebuild<<<scaled_tile_blocks(g.node_count - g.first_and), kBlockSize>>>(b, retry, pass);
  }
  Ready ready{};
  const auto drain_ready = [&] {
    prepare_ready<<<blocks(ands), kBlockSize>>>(b, ready, retry);
    // Narrow graphs have little ready work and benefit from fewer polling lanes.
    if (use_parallel) {
      finish_ready<<<std::min(tiles, 64u), 1>>>(b, ready, retry);
    } else {
      // More SMs can drain the wide frontier after cycle recovery.
      finish_ready<<<tiles, 32>>>(b, ready, retry);
    }
  };
  if (with_ready && ands) {
    // Until compaction the output's two fanin arrays are free. Each holds
    // capacity >= g.node_count words, and live is just as large.
    auto* heads = output.data();
    auto* tasks = heads + g.node_count;
    auto* dependencies = b.live;
    auto* users = scratch.data() + build_words;
    auto* links = users + record_edges;
    if (auto status = check(cudaMemsetAsync(heads, 0, (std::size_t{g.node_count} + ands) *
                                                    sizeof(*heads)), "clear GPU ready queue");
        !status) return status;
    // Depth assignment has already finished using required.
    ready = {heads, dependencies, tasks, users, links, ands, record_edges, b.required};
    drain_ready();
  }
  if (ands) {
    group_unresolved<<<blocks(ands), kBlockSize>>>(b, retry);
    list_unresolved<true><<<blocks(ands), kBlockSize>>>(b, retry);
    prepare_cycle_edges<<<blocks(ands), kBlockSize>>>(b, ready, retry);
    finish_unresolved<false><<<blocks(ands), kBlockSize>>>(b, retry, ready);
    reset_ready<<<blocks(g.node_count), kBlockSize>>>(b, ready);
    drain_ready();
    validate_ready<<<blocks(ands), kBlockSize>>>(b);
  }
  return finalize();
}

}  // namespace aig::gpu::detail
