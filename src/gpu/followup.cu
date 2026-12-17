#include "followup.cuh"

#include <algorithm>
#include <bit>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

namespace aig::gpu::detail {
namespace {

constexpr std::uint32_t kDead = 0xffffffffu;  // fanout word of a node claimed for removal
constexpr NodeId kNoNode = ~NodeId{0};
constexpr unsigned kMaxLocal = std::extent_v<decltype(ReplacementRecord::ands)> / 2;
// The evaluations compare a fanout count with 1 and with 2, so a count that stays above
// them reads the same to every root.
constexpr std::uint32_t kFanoutCompared = 2;
// A user in the index is an AND, or a PO with this bit set.
constexpr std::uint32_t kPoUser = 0x80000000u;

// A 4-leaf cut looks down four hops from a root.
constexpr unsigned kHops = 4;

struct Counters {
  unsigned long long need;  // total AND slots requested by the selected records
  std::uint32_t count;     // node slots handed out
  std::uint32_t created, killed, dropped, moved, active, keys, overflow, bad;
  std::uint32_t broken;    // a redirection chain or a hash probe outran its bound
  std::uint32_t stop;      // kStop* bits
  std::uint32_t changed;   // nodes in the change list
  std::uint32_t pull[kHops];         // walk this hop by scanning fanins
  std::uint32_t reached[kHops + 1];  // seed list, then new entries at each hop
  std::uint32_t replaced;  // nodes redirected in this commit, in the order of their waves
  std::uint32_t users;     // users gathered by the sweep waves
  std::uint32_t replaced_done[2], users_done[2];  // where each wave starts, by parity
  std::uint32_t linked;    // users added to the index pool
  std::uint32_t relink;    // the pool ran out: the index misses users until it is rebuilt
  std::uint32_t sweeping;  // the sweep waves left work for the host
  std::uint32_t room;      // the hash could fill up during the next round
  std::uint32_t base;      // node slots at the start of the round
  std::uint32_t live;      // live ANDs
  std::uint32_t rounds, committed;
  std::uint32_t round_created, round_killed, round_dropped;  // totals at the round start
  std::uint32_t evaluate;  // the listed roots wait for an evaluation by the host
  // The winners of the commit. Rounds enqueued after a stop leave it alone, so a commit
  // the host finishes keeps its count.
  std::uint32_t winners;
  std::uint32_t listings;  // frontiers listed since the start of the pass
};
constexpr std::size_t kCounterWords = sizeof(Counters) / sizeof(std::uint32_t);

__device__ inline bool test_and_set(std::uint32_t* bits, NodeId id) {
  const auto bit = 1u << (id & 31u);
  return (atomicOr(bits + (id >> 5), bit) & bit) != 0;
}

__device__ inline void clear_bit(std::uint32_t* bits, NodeId id) {
  atomicAnd(bits + (id >> 5), ~(1u << (id & 31u)));
}

}  // namespace

// Levels are upper bounds that fall strictly along every edge. A follow-up replacement
// never has a higher level than its root, so the bounds stay valid without recomputing
// them, the graph stays acyclic, and sorting by them gives a topological order.
struct Followup::View {
  Lit* fanin0;
  Lit* fanin1;
  Lit* pos;
  std::uint32_t* fan;
  std::uint32_t* lvl;
  std::uint8_t* low;     // fanout was at most kFanoutCompared at the last listing
  Lit* redir;            // where the users of a removed node go; a stack link once it is dead
  std::uint32_t* gone;   // one bit per node with a redirection
  NodeId* list;          // active roots, overwritten from slot zero by redirects
  NodeId* changed;       // nodes whose marks the commit set
  NodeId* walk;          // the frontier walk, then the winner outputs and the gathered users
  std::uint32_t* noted;  // one bit per node in `changed`
  std::uint32_t* seen;   // one bit per node in `walk`
  std::uint8_t* fresh;   // node is new or has new fanins
  std::uint8_t* touched; // fanout set changed
  std::uint8_t* found;   // the last evaluation found a candidate here
  std::uint8_t* dist;    // hops left from a changed node
  // The users index: a fixed part for the nodes below `indexed`, built from the graph,
  // and a pool of users added since, linked per node. Entries go stale when a user
  // changes its fanins or dies, so every reader checks the user against the graph.
  const std::uint32_t* index_begin;
  const std::uint32_t* index_users;
  std::uint32_t* pool_head;
  std::uint32_t* pool_user;
  std::uint32_t* pool_next;
  Counters* c;
  HashView hash;
  NodeId first_and;
  std::uint32_t po_count, capacity, indexed, pool;

  // Every hop appends a separate segment. Its readers never observe an
  // increment of the tail before the corresponding node has been stored.
  __device__ std::uint32_t walk_size(unsigned hop) const {
    std::uint32_t size = 0;
    for (unsigned i = 0; i <= hop; ++i) size += c->reached[i];
    return size;
  }

  __device__ bool halted() const { return c->stop != 0; }
  __device__ bool live(NodeId id) const { return fanin0[id] != kLitInvalid; }
  __device__ bool is_gone(NodeId id) const { return (gone[id >> 5] >> (id & 31u)) & 1u; }

  __device__ void note(NodeId id) const {
    if (pool && !test_and_set(noted, id)) changed[atomicAdd(&c->changed, 1u)] = id;
  }
  __device__ void mark_fresh(NodeId id) const {
    fresh[id] = 1;
    note(id);
  }
  __device__ void mark_touched(NodeId id) const {
    touched[id] = 1;
    note(id);
  }

  // Records that `user` now reads `node`. Without room the index misses the user until
  // it is rebuilt, and the sweeps scan the whole graph meanwhile.
  __device__ void link(std::uint32_t user, NodeId node) const {
    if (!pool) return;
    const auto at = atomicAdd(&c->linked, 1u);
    if (at >= pool) {
      atomicExch(&c->relink, 1u);
      return;
    }
    pool_user[at] = user;
    pool_next[at] = atomicExch(pool_head + node, at);
  }

  // Calls f(user) for every entry of node in the index. A pool chain holds distinct
  // entries, so it ends within the pool size.
  template <class F>
  __device__ void for_users(NodeId node, F&& f) const {
    if (node < indexed) {
      for (auto k = index_begin[node], end = index_begin[node + 1]; k < end; ++k)
        f(index_users[k]);
    }
    std::uint32_t steps = 0;
    for (auto at = pool_head[node]; at != kNoNode; at = pool_next[at]) {
      if (at >= pool || ++steps > pool) {
        atomicExch(&c->broken, 1u);
        return;
      }
      f(pool_user[at]);
    }
  }

  // The same visit split over the lanes of a warp: the lanes stride over the fixed part,
  // lane 0 walks the pool.
  template <class F>
  __device__ void for_users_lanes(NodeId node, unsigned lane, F&& f) const {
    if (node < indexed) {
      for (auto k = index_begin[node] + lane, end = index_begin[node + 1]; k < end; k += 32)
        f(index_users[k]);
    }
    if (lane != 0) return;
    std::uint32_t steps = 0;
    for (auto at = pool_head[node]; at != kNoNode; at = pool_next[at]) {
      if (at >= pool || ++steps > pool) {
        atomicExch(&c->broken, 1u);
        return;
      }
      f(pool_user[at]);
    }
  }

  // Whether `user` from the index of `node` still reads it.
  __device__ bool reads(NodeId user, NodeId node) const {
    return live(user) && ((fanin0[user] >> 1) == node || (fanin1[user] >> 1) == node);
  }

  __device__ void redirect(NodeId id, Lit to) const {
    redir[id] = to;
    // A reader that sees the bit must also see the target.
    __threadfence();
    atomicOr(gone + (id >> 5), 1u << (id & 31u));
    atomicAdd(&c->moved, 1u);
    // Active roots have been consumed. The first redirect reuses list[0].
    list[atomicAdd(&c->replaced, 1u)] = id;
  }
  // Redirections lead to distinct nodes, so a chain visits each slot at most once.
  __device__ Lit resolve(Lit lit) const {
    for (std::uint32_t steps = 0; is_gone(lit >> 1); ++steps) {
      if (steps == capacity) {
        atomicExch(&c->broken, 1u);
        return 0;
      }
      lit = redir[lit >> 1] ^ (lit & 1u);
    }
    return lit;
  }

  // A removed node keeps its key with an empty ID, so probes continue past it and a
  // later node with the same fanins takes the slot again.
  __device__ void forget(Lit a, Lit b, NodeId node) const {
    const auto key = HashView::key(min(a, b), max(a, b));
    auto s = hash.slot(key);
    // A probe visits every slot at most once.
    for (std::size_t probes = 0; probes <= hash.mask; ++probes, s = (s + 1) & hash.mask) {
      const auto at = hash.keys[s];
      if (at == kEmpty) return;
      if (at == key) {
        atomicCAS(hash.ids + s, node, kNoNode);
        return;
      }
    }
    atomicExch(&c->broken, 1u);
  }

  // The slot of (a, b), claimed if the key is new. kNoNode when the table is full.
  __device__ std::size_t slot_of(Lit x, Lit y) const {
    const auto key = HashView::key(min(x, y), max(x, y));
    auto s = hash.slot(key);
    for (std::size_t probes = 0; probes <= hash.mask; ++probes, s = (s + 1) & hash.mask) {
      auto at = hash.keys[s];
      if (at == kEmpty) {
        // Always leave an empty slot so every probe ends.
        if (atomicAdd(&c->keys, 1u) + 2 > hash.mask) {
          atomicSub(&c->keys, 1u);
          atomicExch(&c->overflow, 1u);
          return kNoNode;
        }
        at = atomicCAS(hash.keys + s, kEmpty, key);
        if (at == kEmpty) return s;
        atomicSub(&c->keys, 1u);
      }
      if (at == key) return s;
    }
    atomicExch(&c->broken, 1u);
    return kNoNode;
  }

  // The node that holds (a, b) once this returns: `mine` if no live node had them.
  __device__ NodeId claim(Lit a, Lit b, NodeId mine) const {
    const auto s = slot_of(a, b);
    if (s == kNoNode) return kNoNode;
    // Each failed exchange saw another node take the slot, and a node takes it at most
    // once per claim of its own, so the attempts are bounded by the node slots.
    for (std::uint32_t attempt = 0; attempt <= capacity; ++attempt) {
      const auto prior = atomicCAS(hash.ids + s, kNoNode, mine);
      if (prior == kNoNode) return mine;
      // A replaced root still holds its key, and its replacement may be built on `mine`,
      // so `mine` takes the key and does not merge into the root.
      if (!is_gone(prior)) return prior;
      if (atomicCAS(hash.ids + s, prior, mine) == prior) return mine;
    }
    atomicExch(&c->broken, 1u);
    return kNoNode;
  }

  // AND of two literals of the current graph. `spare` is a node slot this thread took
  // and did not use.
  __device__ Lit intern(Lit x, Lit y, NodeId& spare) const {
    const Lit a = min(x, y), b = max(x, y);
    if (a == 0 || (a ^ 1u) == b) return 0;
    if (a == 1 || a == b) return b;
    const auto level = 1 + max(lvl[a >> 1], lvl[b >> 1]);
    const auto s = slot_of(a, b);
    if (s == kNoNode) return 0;
    auto owner = hash.ids[s];
    if (owner == kNoNode) {
      if (spare == 0) {
        spare = atomicAdd(&c->count, 1u);
        if (spare >= capacity) {
          atomicExch(&c->overflow, 1u);
          spare = 0;
          return 0;
        }
      }
      fanin0[spare] = a;
      fanin1[spare] = b;
      lvl[spare] = level;
      fan[spare] = 0;
      low[spare] = 1;
      if (pool) pool_head[spare] = kNoNode;
      fresh[spare] = 1;
      // Whoever finds the node in the table must also find its fields.
      __threadfence();
      owner = atomicCAS(hash.ids + s, kNoNode, spare);
      if (owner == kNoNode) {
        owner = spare;
        spare = 0;
        note(owner);
        atomicAdd(fan + (a >> 1), 1u);
        atomicAdd(fan + (b >> 1), 1u);
        mark_touched(a >> 1);
        mark_touched(b >> 1);
        link(owner, a >> 1);
        link(owner, b >> 1);
        atomicAdd(&c->created, 1u);
        return owner << 1;
      }
    }
    // The same fanins give the same level, so the lower bound holds for both.
    atomicMin(lvl + owner, level);
    return owner << 1;
  }

  // Moves one use of a redirected node in the fanin slots of `node`, as every sweep wave
  // does. A user whose new fanins already exist merges into that node and is redirected in
  // turn, which the next wave picks up.
  __device__ void move_uses(NodeId node) const {
    const Lit a = fanin0[node], b = fanin1[node];
    const bool move_a = is_gone(a >> 1), move_b = is_gone(b >> 1);
    if (!move_a && !move_b) return;
    const Lit to_a = move_a ? resolve(a) : a, to_b = move_b ? resolve(b) : b;
    forget(a, b, node);
    const auto move = [&](Lit from, Lit to) {
      atomicSub(fan + (from >> 1), 1u);
      atomicAdd(fan + (to >> 1), 1u);
      note(from >> 1);
      mark_touched(to >> 1);
      link(node, to >> 1);
    };
    if (move_a) move(a, to_a);
    if (move_b) move(b, to_b);
    const Lit lo = min(to_a, to_b), hi = max(to_a, to_b);
    // The node keeps one reference per fanin slot until it is removed.
    fanin0[node] = lo;
    fanin1[node] = hi;
    Lit to = kLitInvalid;
    // The new fanins bound the level of the node and of any node with the same fanins.
    const auto level = 1 + max(lvl[lo >> 1], lvl[hi >> 1]);
    if (lo == 0 || (lo ^ 1u) == hi) {
      to = 0;
    } else if (lo == 1 || lo == hi) {
      to = hi;
    } else {
      const auto owner = claim(lo, hi, node);
      if (owner == kNoNode) return;
      if (owner != node) {
        to = owner << 1;
        atomicMin(lvl + owner, min(level, lvl[node]));
      }
    }
    if (to == kLitInvalid) {
      mark_fresh(node);
      if (level < lvl[node]) lvl[node] = level;
      return;
    }
    redirect(node, to);
  }

  __device__ void move_po(std::uint32_t i) const {
    const Lit lit = pos[i];
    if (!is_gone(lit >> 1)) return;
    const Lit to = resolve(lit);
    if (atomicCAS(pos + i, lit, to) != lit) return;
    atomicSub(fan + (lit >> 1), 1u);
    atomicAdd(fan + (to >> 1), 1u);
    note(lit >> 1);
    mark_touched(to >> 1);
    link(kPoUser | i, to >> 1);
  }
};

namespace {

using View = Followup::View;

// Grid-stride loop over a count the device holds.
template <class F>
__device__ void each(std::uint32_t count, F&& f) {
  for (auto i = thread_index(); i < count; i += gridDim.x * blockDim.x) f(i);
}

// A warp per item, so a node with many users spreads them over the lanes. The kernels
// that use it launch whole warps.
static_assert(kBlockSize % 32 == 0);
template <class F>
__device__ void each_warp(std::uint32_t count, F&& f) {
  const unsigned lane = threadIdx.x & 31u;
  const auto warps = max(1u, gridDim.x * blockDim.x / 32);
  for (auto i = thread_index() / 32; i < count; i += warps) f(i, lane);
}

__global__ void fu_begin(View p, AnalysisView a, const std::uint32_t* info, std::uint32_t count) {
  const auto node = thread_index();
  if (node == 0) {
    auto* words = reinterpret_cast<std::uint32_t*>(p.c);
    for (unsigned w = 0; w < kCounterWords; ++w) words[w] = 0;
    p.c->count = count;
    p.c->keys = count - p.first_and;
    p.c->live = count - p.first_and;
  }
  if (node >= count) return;
  const auto fanout = a.fanout[node];
  p.fan[node] = fanout;
  p.lvl[node] = a.level[node];
  const auto word = info[node];
  const bool same = node < p.first_and || (word & kInfoSame);
  const auto before = word >> kInfoFanoutShift;
  const bool merged = before == kInfoFanoutMerged;
  const bool changed = same && before != kInfoFanoutSame &&
                       (merged || before != min(fanout, kInfoFanoutMerged - 1));
  p.low[node] = merged || (changed && before <= kFanoutCompared) || fanout <= kFanoutCompared;
  p.fresh[node] = !same || (word & kInfoTarget);
  p.found[node] = same && (word & kInfoCarry);
  if (changed) p.touched[node] = 1;
  if (!same) {
    p.touched[p.fanin0[node] >> 1] = 1;
    p.touched[p.fanin1[node] >> 1] = 1;
  }
}

// Recount live uses when rebuilding an index after in-place edits.
__global__ void fu_count_users(View p, std::uint32_t count, std::uint32_t* counts) {
  const auto i = thread_index();
  if (i < p.po_count) atomicAdd(counts + (p.pos[i] >> 1), 1u);
  const NodeId node = p.first_and + i;
  if (node >= count || !p.live(node)) return;
  atomicAdd(counts + (p.fanin0[node] >> 1), 1u);
  atomicAdd(counts + (p.fanin1[node] >> 1), 1u);
}

__global__ void fu_fill_users(View p, std::uint32_t count, std::uint32_t* cursor,
                              std::uint32_t* users) {
  const auto i = thread_index();
  const auto put = [&](NodeId node, std::uint32_t user) {
    // Reserve consecutive slots with a single atomic for lanes sharing a fanin.
    const auto peers = __match_any_sync(__activemask(), node);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned leader = __ffs(peers) - 1;
    const auto base = lane == leader ? atomicAdd(cursor + node, __popc(peers)) : 0u;
    const auto rank = __popc(peers & ((1u << lane) - 1));
    users[p.index_begin[node] + __shfl_sync(peers, base, leader) + rank] = user;
  };
  if (i < p.po_count) put(p.pos[i] >> 1, kPoUser | i);
  const NodeId node = p.first_and + i;
  if (node >= count || !p.live(node)) return;
  put(p.fanin0[node] >> 1, node);
  put(p.fanin1[node] >> 1, node);
}

__global__ void fu_seed(View p, std::uint32_t count) {
  const NodeId node = thread_index();
  if (node >= count || p.halted()) return;
  // An input is never removed with a root, so its count only matters as a new fanin.
  const bool seed = p.live(node) &&
      (p.fresh[node] || (node >= p.first_and && p.touched[node] &&
                         (p.low[node] || p.fan[node] <= kFanoutCompared)));
  p.dist[node] = seed ? kHops + 1 : 0;
}

// One fanout hop over the whole graph. Levels are tightened where the graph changed.
__global__ void fu_spread(View p, std::uint32_t count) {
  const NodeId node = p.first_and + thread_index();
  if (node >= count || p.halted() || !p.live(node)) return;
  const NodeId a = p.fanin0[node] >> 1, b = p.fanin1[node] >> 1;
  const unsigned below = max(p.dist[a], p.dist[b]);
  if (below < 2) return;
  if (below - 1 > p.dist[node]) p.dist[node] = static_cast<std::uint8_t>(below - 1);
  const auto level = 1 + max(p.lvl[a], p.lvl[b]);
  if (level < p.lvl[node]) p.lvl[node] = level;
}

// Lists the roots and clears the marks of the whole graph, for the first round.
__global__ void fu_list(View p, std::uint32_t count) {
  const NodeId node = thread_index();
  if (node >= count || p.halted()) return;
  if (node >= p.first_and && p.live(node) && p.fan[node] != 0 && (p.dist[node] || p.found[node]))
    p.list[atomicAdd(&p.c->active, 1u)] = node;
  for (auto* marks : {p.fresh, p.touched, p.found, p.dist}) {
    if (marks[node]) marks[node] = 0;
  }
  p.low[node] = p.fan[node] <= kFanoutCompared;
}

// The start of a round. One thread.
__global__ void fu_round_begin(View p) {
  auto& c = *p.c;
  if (c.stop) return;
  c.active = c.replaced = c.users = 0;
  for (auto& count : c.reached) count = 0;
  for (auto& flag : c.pull) flag = 0;
  c.need = 0;
  c.replaced_done[0] = c.users_done[0] = 0;
  c.base = c.count;
  c.round_created = c.created;
  c.round_killed = c.killed;
  c.round_dropped = c.dropped;
  // A round adds fewer keys than there are ANDs: one per new AND, of which there are
  // fewer than removed ones, and one per rewired node that stays. Rebuilding only helps
  // while removed nodes still hold keys, so a table rebuilt at the start of the round does
  // not stop it again.
  c.room = std::uint64_t{c.keys} + c.live + 2 > p.hash.mask && c.keys > c.live;
  if (c.relink || c.room) c.stop |= kStopHost;
}

// Compare one warp walking the widest row (even slower for linked users)
// with the per-thread work of scanning the graph. The current hop reads
// only its own slot while discoveries plan the next hop.
__device__ inline void plan_hop(View p, NodeId node, unsigned hop) {
  if (hop == kHops) return;
  const auto threads = gridDim.x * blockDim.x;
  const auto rows = (p.c->count - p.first_and + threads - 1) / threads;
  if (p.fan[node] > rows * warpSize) atomicExch(&p.c->pull[hop], 1u);
}

// The changed nodes that seed the walk, and the roots the last evaluation found a
// candidate at. Clears their marks.
__global__ void fu_seed_listed(View p) {
  if (p.halted()) return;
  each(p.c->changed, [&](std::uint32_t i) {
    const NodeId node = p.changed[i];
    clear_bit(p.noted, node);
    const bool seed = p.live(node) &&
        (p.fresh[node] || (node >= p.first_and && p.touched[node] &&
                           (p.low[node] || p.fan[node] <= kFanoutCompared)));
    const bool carried = p.found[node];
    p.fresh[node] = p.touched[node] = p.dist[node] = p.found[node] = 0;
    p.low[node] = p.fan[node] <= kFanoutCompared;
    if (!seed && !carried) return;
    if (seed) {
      p.dist[node] = kHops + 1;
      plan_hop(p, node, 0);
    }
    if (!test_and_set(p.seen, node)) p.walk[atomicAdd(&p.c->reached[0], 1u)] = node;
  });
}

// One fanout hop from the walked nodes `from` hops left. Every node reached first at
// this hop has the same distance, so plain stores suffice.
__global__ void fu_hop(View p, unsigned hop) {
  if (p.halted()) return;
  const auto end = p.walk_size(hop);
  const auto from = kHops + 1 - hop;
  const auto to = static_cast<std::uint8_t>(from - 1);
  // The seed list consumed the fresh marks. Alternate the two distance
  // arrays so a scan reads a stable frontier even for adjacent ANDs.
  const bool odd = hop & 1;
  const auto* current = odd ? p.fresh : p.dist;
  auto* next = odd ? p.dist : p.fresh;
  const auto visited = [&](NodeId id) { return current[id] || next[id]; };
  const auto reach = [&](NodeId user, NodeId a, NodeId b) {
    next[user] = to;
    plan_hop(p, user, hop + 1);
    atomicMin(p.lvl + user, 1 + max(p.lvl[a], p.lvl[b]));
    if (!test_and_set(p.seen, user))
      p.walk[end + atomicAdd(&p.c->reached[hop + 1], 1u)] = user;
  };
  if (p.c->pull[hop]) {
    each(p.c->count - p.first_and, [&](std::uint32_t i) {
      const NodeId user = p.first_and + i;
      if (!p.live(user) || visited(user)) return;
      const NodeId a = p.fanin0[user] >> 1, b = p.fanin1[user] >> 1;
      if (current[a] == from || current[b] == from) reach(user, a, b);
    });
    return;
  }
  // Carried roots occupy seed slots even if reached on a later hop.
  // Other entries can be sources only in the most recent segment.
  const auto seeds = p.c->reached[0];
  const auto recent = hop ? p.c->reached[hop] : 0u;
  each_warp(seeds + recent, [&](std::uint32_t i, unsigned lane) {
    const NodeId node = p.walk[i < seeds ? i : end - recent + (i - seeds)];
    if (current[node] != from) return;
    p.for_users_lanes(node, lane, [&](std::uint32_t user) {
      if ((user & kPoUser) || !p.reads(user, node) || visited(user)) return;
      reach(user, p.fanin0[user] >> 1, p.fanin1[user] >> 1);
    });
  });
}

__global__ void fu_list_walk(View p) {
  if (p.halted()) return;
  each(p.walk_size(kHops), [&](std::uint32_t i) {
    const NodeId node = p.walk[i];
    clear_bit(p.seen, node);
    p.dist[node] = p.fresh[node] = 0;
    if (node >= p.first_and && p.live(node) && p.fan[node] != 0)
      p.list[atomicAdd(&p.c->active, 1u)] = node;
  });
}

// The end of a frontier. One thread.
__global__ void fu_listed(View p, std::uint32_t device_roots, std::uint32_t* posted) {
  auto& c = *p.c;
  if (!c.stop) {
    c.changed = 0;
    if (!c.active) {
      c.stop |= kStopDone;
    } else if (c.active > device_roots) {
      c.evaluate = 1;
      c.stop |= kStopHost;
    }
  }
  auto* host = static_cast<volatile std::uint32_t*>(posted);
  host[0] = c.stop;
  __threadfence_system();
  host[1] = ++c.listings;
  __threadfence_system();
}

__global__ void fu_carry_found(View p) {
  if (p.halted()) return;
  each(p.c->active, [&](std::uint32_t i) {
    const NodeId node = p.list[i];
    if (p.found[node]) p.note(node);
  });
}

__global__ void fu_check(View p, std::uint32_t count) {
  const NodeId node = p.first_and + thread_index();
  if (node >= count || !p.live(node)) return;
  for (const Lit lit : {p.fanin0[node], p.fanin1[node]}) {
    const NodeId f = lit >> 1;
    if (f >= count || p.is_gone(f) || (f >= p.first_and && !p.live(f)) || p.lvl[f] >= p.lvl[node])
      atomicAdd(&p.c->bad, 1u);
  }
}

__global__ void fu_need(View p, const ReplacementRecord* records, const std::uint32_t* winners) {
  if (p.halted()) return;
  unsigned long long need = 0;
  each(*winners, [&](std::uint32_t w) { need += records[w].and_count; });
  if (need) atomicAdd(&p.c->need, need);
}

// Records name old nodes below `local_base` and their own ANDs from it on.
__global__ void fu_create(View p, const ReplacementRecord* records, const std::uint32_t* winners,
                          NodeId local_base, Lit* outs) {
  if (p.halted()) return;
  const auto count = *winners;
  const auto base = p.c->base;
  // Every thread reaches the same decision from values no thread changes here.
  const bool fits = p.c->need <= p.capacity - base;
  if (!count || !fits) {
    if (thread_index() == 0) p.c->stop |= count ? kStopRestart : kStopDone;
    return;
  }
  each(count, [&](std::uint32_t w) {
    const auto& rec = records[w];
    const auto root = rec.match.root;
    outs[w] = kLitInvalid;
    if (rec.match.gain <= 0 || rec.and_count > kMaxLocal || root < p.first_and || root >= base ||
        !p.live(root)) return;
    Lit local[kMaxLocal]{};
    NodeId spare = 0;
    const auto operand = [&](Lit lit) {
      const auto id = lit >> 1;
      return id < local_base ? lit : local[id - local_base] ^ (lit & 1u);
    };
    for (std::uint32_t i = 0; i < rec.and_count; ++i)
      local[i] = p.intern(operand(rec.ands[2 * i]), operand(rec.ands[2 * i + 1]), spare);
    const Lit out = operand(rec.output);
    if (spare) p.fanin0[spare] = kLitInvalid;
    if ((out >> 1) == root) return;
    outs[w] = out;
    // Listing has cleared the distances. Mark winning roots there until
    // the next seed pass, which visits every noted node before walking.
    p.dist[root] = 1;
    p.note(root);
  });
}

// Two selected roots can name each other as their replacement. The one that is lower in
// (level, ID) keeps its place, so every chain of redirections ends.
__global__ void fu_redirect(View p, const ReplacementRecord* records,
                            const std::uint32_t* winners, const Lit* outs) {
  if (p.halted()) return;
  const auto base = p.c->base;
  each(*winners, [&](std::uint32_t w) {
    const auto out = outs[w];
    if (out == kLitInvalid) {
      atomicAdd(&p.c->dropped, 1u);
      return;
    }
    const auto root = records[w].match.root;
    const NodeId to = out >> 1;
    if (to >= p.first_and && to < base && p.dist[to]) {
      const auto there = p.lvl[to], here = p.lvl[root];
      if (there > here || (there == here && to > root)) {
        atomicAdd(&p.c->dropped, 1u);
        return;
      }
    }
    p.redirect(root, out);
  });
}

// One sweep wave gathers the users of the nodes the last wave redirected, then moves
// their uses. A node redirected while it moves is gathered by the next wave. Without a
// complete index a wave visits the whole graph instead.
__global__ void fu_gather(View p, unsigned parity) {
  if (p.halted()) return;
  const auto first = p.c->replaced_done[parity], end = p.c->replaced;
  if (thread_index() == 0) p.c->replaced_done[parity ^ 1u] = end;
  const auto add = [&](NodeId user) {
    // The waves of a round can gather a node again once its other fanin moves, so the
    // gathered users run past the node slots. A wave gathers each node once and its moves
    // clear the marks, so a ring of one slot per node holds every wave.
    if (!test_and_set(p.seen, user)) p.walk[atomicAdd(&p.c->users, 1u) % p.capacity] = user;
  };
  if (!p.pool || p.c->relink) {
    if (first == end) return;
    each(max(p.c->count, p.po_count), [&](std::uint32_t i) {
      if (i < p.po_count) p.move_po(i);
      const NodeId node = i;
      if (node < p.first_and || node >= p.c->count || !p.live(node) || p.is_gone(node)) return;
      if (p.is_gone(p.fanin0[node] >> 1) || p.is_gone(p.fanin1[node] >> 1)) add(node);
    });
    return;
  }
  each_warp(end - first, [&](std::uint32_t i, unsigned lane) {
    const NodeId node = p.list[first + i];
    p.for_users_lanes(node, lane, [&](std::uint32_t user) {
      if (user & kPoUser) {
        const auto po = user & ~kPoUser;
        if ((p.pos[po] >> 1) == node) p.move_po(po);
      } else if (p.reads(user, node) && !p.is_gone(user)) {
        add(user);
      }
    });
  });
}

__global__ void fu_move(View p, unsigned parity) {
  if (p.halted()) return;
  const auto first = p.c->users_done[parity], end = p.c->users;
  if (thread_index() == 0) p.c->users_done[parity ^ 1u] = end;
  each(end - first, [&](std::uint32_t i) {
    const NodeId node = p.walk[(first + i) % p.capacity];
    clear_bit(p.seen, node);
    if (p.live(node) && !p.is_gone(node)) p.move_uses(node);
  });
}

// After the enqueued waves. Keeps the winner count of the commit, which a round enqueued
// behind a stop leaves alone. One thread.
__global__ void fu_sweep_check(View p, unsigned parity, const std::uint32_t* selected) {
  auto& c = *p.c;
  if (c.stop) return;
  if (selected) c.winners = *selected;
  if (c.broken || c.overflow) {
    c.stop |= kStopBroken;
  } else if (c.replaced_done[parity] != c.replaced) {
    c.sweeping = 1;
    c.stop |= kStopHost;
  }
}

// Removes the nodes left without a use, and below them every node that loses its last one.
// A node is claimed for removal once, so the walk from each seed ends.
__global__ void fu_remove(View p) {
  if (p.halted()) return;
  // The sweep list contains every redirected node, both winning roots
  // and merged users. New nodes without users also need a removal seed.
  const auto replaced = p.c->replaced, base = p.c->base, end = p.c->count;
  each(replaced + (end - base), [&](std::uint32_t i) {
    const NodeId seed = i < replaced ? p.list[i] : base + (i - replaced);
    if (!p.live(seed) || atomicCAS(p.fan + seed, 0u, kDead) != 0u) return;
    NodeId stack = 0;
    std::uint32_t killed = 0;
    for (NodeId node = seed;;) {
      const Lit a = p.fanin0[node], b = p.fanin1[node];
      p.forget(a, b, node);
      p.fanin0[node] = kLitInvalid;
      ++killed;
      const NodeId fanins[] = {a >> 1, b >> 1};
      for (const NodeId f : fanins) {
        p.mark_touched(f);
        if (atomicSub(p.fan + f, 1u) == 1u && f >= p.first_and &&
            atomicCAS(p.fan + f, 0u, kDead) == 0u) {
          p.redir[f] = stack;
          stack = f;
        }
      }
      if (!stack) break;
      node = stack;
      stack = p.redir[node];
    }
    atomicAdd(&p.c->killed, killed);
  });
}

// The end of a round. One thread.
__global__ void fu_round_end(View p, const std::uint32_t* winners) {
  auto& c = *p.c;
  if (c.stop) return;
  if (c.broken || c.overflow) {
    c.stop |= kStopBroken;
    return;
  }
  const auto created = c.created - c.round_created, killed = c.killed - c.round_killed;
  ++c.rounds;
  c.committed += *winners - (c.dropped - c.round_dropped);
  c.live = c.live + created - killed;
  if (killed <= created) c.stop |= kStopDone;
  else if (c.relink) c.stop |= kStopHost;
}

__global__ void fu_rehash(View p, std::uint32_t count) {
  const NodeId node = p.first_and + thread_index();
  if (node < count && p.live(node)) p.claim(p.fanin0[node], p.fanin1[node], node);
}

__global__ void fu_level_keys(View p, std::uint32_t count, std::uint32_t dead_key,
                              std::uint32_t* keys, NodeId* ids) {
  const auto i = thread_index();
  const NodeId node = p.first_and + i;
  if (node >= count) return;
  keys[i] = p.live(node) ? min(p.lvl[node], dead_key - 1) : dead_key;
  ids[i] = node;
}

__global__ void fu_place(const NodeId* sorted, NodeId* order, NodeId first_and,
                         std::uint32_t live) {
  const auto i = thread_index();
  if (i < first_and) order[i] = i;
  if (i < live) order[sorted[i]] = first_and + i;
}

__global__ void fu_renumber(View p, const NodeId* sorted, const NodeId* order, std::uint32_t live,
                            Lit* first, Lit* second, Lit* pos) {
  const auto i = thread_index();
  const auto translate = [&](Lit lit) { return (order[lit >> 1] << 1) | (lit & 1u); };
  if (i < p.first_and) {
    first[i] = 0;
    second[i] = 0;
  } else if (i < p.first_and + live) {
    const auto from = sorted[i - p.first_and];
    const Lit a = translate(p.fanin0[from]), b = translate(p.fanin1[from]);
    first[i] = min(a, b);
    second[i] = max(a, b);
  }
  if (i < p.po_count) pos[i] = translate(p.pos[i]);
}

__global__ void fu_unchanged(std::uint32_t nodes, std::uint32_t* info) {
  const auto i = thread_index();
  if (i < nodes) info[i] = kInfoSame | (kInfoFanoutSame << kInfoFanoutShift);
}

__global__ void fu_carry(View p, const NodeId* order, std::uint32_t active, std::uint32_t* info) {
  const auto i = thread_index();
  if (i < active) atomicOr(info + order[p.list[i]], kInfoCarry);
}

}  // namespace

Followup::View Followup::view() const {
  auto* words = words_.data();
  const std::size_t n = capacity_;
  const auto mask_words = n / 32 + 1;
  auto* arrays = words + kCounterWords;
  auto* bits = arrays + 6 * n;
  // The mark bytes follow the bit masks in the same allocation.
  auto* flags = reinterpret_cast<std::uint8_t*>(bits + 3 * mask_words);
  auto* index = pool_ ? index_base() + index_offset_ : nullptr;
  auto* users = index ? index + indexed_ + 1 : nullptr;
  auto* heads = users ? users + index_edges() : nullptr;
  auto* links = heads ? heads + n : nullptr;
  return {fanin0_, fanin1_, pos_, arrays, arrays + n, flags + 4 * n, arrays + 2 * n,
          bits, arrays + 3 * n, arrays + 4 * n, arrays + 5 * n,
          bits + mask_words, bits + 2 * mask_words,
          flags, flags + n, flags + 2 * n, flags + 3 * n,
          index, users, heads, links, links ? links + pool_ : nullptr,
          reinterpret_cast<Counters*>(words), hash_, first_and_, po_count_, capacity_, indexed_,
          pool_};
}

FollowupInput Followup::input() const {
  const auto p = view();
  FollowupInput in{{fanin0_, fanin1_, pos_, count_, first_and_, po_count_},
                   {p.fan, p.lvl, nullptr, depth_, count_}, p.list, active_, p.found, capacity_};
  in.listed = &p.c->active;
  in.halt = in.stop = &p.c->stop;
  in.host_evaluate = &p.c->evaluate;
  return in;
}

const std::uint32_t* Followup::active_count() const { return &view().c->active; }
const std::uint32_t* Followup::stop_flag() const { return &view().c->stop; }

Status Followup::broken_edges(std::uint32_t& edges) const {
  const auto p = view();
  if (auto status = check(cudaMemsetAsync(&p.c->bad, 0, sizeof(p.c->bad)),
                          "clear follow-up edge check"); !status) return status;
  if (count_ > first_and_) fu_check<<<blocks(count_ - first_and_), kBlockSize>>>(p, count_);
  if (auto status = check(cudaGetLastError(), "check follow-up edges"); !status) return status;
  return copy_and_wait(&edges, &p.c->bad, sizeof(edges), cudaMemcpyDeviceToHost, nullptr);
}

Status Followup::make_room(cudaStream_t stream) {
  const auto p = view();
  const auto slots = hash_.mask + 1;
  if (auto status = check(cudaMemsetAsync(hash_.keys, 0xff, slots * sizeof(HashKey), stream),
                          "clear follow-up hash"); !status) return status;
  if (auto status = check(cudaMemsetAsync(hash_.ids, 0xff, slots * sizeof(NodeId), stream),
                          "clear follow-up hash"); !status) return status;
  if (auto status = check(cudaMemsetAsync(&p.c->keys, 0, sizeof(p.c->keys), stream),
                          "clear follow-up hash"); !status) return status;
  if (count_ > first_and_)
    fu_rehash<<<blocks(count_ - first_and_), kBlockSize, 0, stream>>>(p, count_);
  hash_full_ = false;
  return check(cudaGetLastError(), "rebuild follow-up hash");
}

Status Followup::discard() {
  return words_.discard();
}

Status Followup::build_users(cudaStream_t stream, const std::uint32_t* initial_fanout) {
  // Users of the live ANDs and the POs; the pool takes a quarter more before the index is
  // built again, which keeps the rebuilds a fixed share of the edits.
  // During a sweep live_ands_ does not yet include newly interned nodes.
  // Bound the deferred index by all assigned AND slots, including holes.
  const auto ands = deferred_index_ ? count_ - first_and_ : live_ands_;
  const std::size_t edges = 2 * std::size_t{ands} + po_count_;
  indexed_ = count_;
  index_edges_ = edges;
  pool_ = static_cast<std::uint32_t>(edges / 4 + 1);
  const std::size_t n = capacity_;
  // begin() sized the index for every node slot and every edge they can have.
  if (indexed_ + 1 + edges + n + 2 * std::size_t{pool_} > index_words_)
    return std::unexpected("GPU follow-up users index exceeds its reservation");
  const auto p = view();
  auto* cursor = p.pool_head;
  auto* begin = index_base() + index_offset_;
  const auto threads = std::max(count_ - first_and_, po_count_);
  // The first index uses the snapshot counts, including PO references. After
  // edits, recount into the cursor array so dead slots contribute zero.
  const auto* counts = initial_fanout;
  if (!counts) {
    if (auto status = check(cudaMemsetAsync(cursor, 0, indexed_ * sizeof(*cursor), stream),
                            "count follow-up users"); !status) return status;
    if (threads) fu_count_users<<<blocks(threads), kBlockSize, 0, stream>>>(p, count_, cursor);
    if (auto status = check(cudaGetLastError(), "count follow-up users"); !status) return status;
    counts = cursor;
  }
  // There are exactly indexed_ counts. Write the leading zero separately.
  if (auto status = check(cudaMemsetAsync(begin, 0, sizeof(*begin), stream),
                          "start follow-up user offsets"); !status) return status;
  std::size_t bytes = 0;
  if (auto status = check(cub::DeviceScan::InclusiveSum(nullptr, bytes, counts, begin + 1,
                                                       indexed_, stream),
                          "size follow-up user scan"); !status) return status;
  if (bytes > scan_bytes_) return std::unexpected("GPU follow-up user scan exceeds its reservation");
  if (auto status = check(cub::DeviceScan::InclusiveSum(index_base() + scan_offset_, bytes, counts,
                                                       begin + 1, indexed_, stream),
                          "scan follow-up users"); !status) return status;
  if (auto status = check(cudaMemsetAsync(cursor, 0, indexed_ * sizeof(*cursor), stream),
                          "place follow-up users"); !status) return status;
  if (threads)
    fu_fill_users<<<blocks(threads), kBlockSize, 0, stream>>>(p, count_, cursor,
                                                              begin + indexed_ + 1);
  if (auto status = check(cudaGetLastError(), "place follow-up users"); !status) return status;
  if (auto status = check(cudaMemsetAsync(p.pool_head, 0xff, n * sizeof(*p.pool_head), stream),
                          "clear follow-up user pool"); !status) return status;
  if (auto status = check(cudaMemsetAsync(&p.c->linked, 0, sizeof(p.c->linked), stream),
                          "clear follow-up user pool"); !status) return status;
  return check(cudaMemsetAsync(&p.c->relink, 0, sizeof(p.c->relink), stream),
               "clear follow-up user pool");
}

Followup::~Followup() {
  if (posted_) cudaFreeHost(posted_);
}

Status Followup::begin(Lit* fanin0, Lit* fanin1, Lit* pos, AigView graph, std::uint32_t capacity,
                       AnalysisView analysis, const std::uint32_t* info, HashView hash,
                       WordBuffer* deferred_index) {
  if (!posted_) {
    void* word = nullptr;
    if (auto status = check(cudaHostAlloc(&word, 2 * sizeof(std::uint32_t), cudaHostAllocMapped),
                            "allocate follow-up stop word"); !status) return status;
    posted_ = static_cast<std::uint32_t*>(word);
  }
  posted_[0] = posted_[1] = 0;
  listings_ = 0;
  fanin0_ = fanin0;
  fanin1_ = fanin1;
  pos_ = pos;
  hash_ = hash;
  depth_ = analysis.depth;
  first_and_ = graph.first_and;
  po_count_ = graph.po_count;
  capacity_ = capacity;
  count_ = graph.node_count;
  live_ands_ = count_ - first_and_;
  active_ = stop_ = 0;
  need_ = 0;
  edited_ = sweeping_ = hash_full_ = false;
  first_ = true;
  counts_ = {};
  if (!grid_) {
    int device = 0, processors = 0;
    if (auto status = check(cudaGetDevice(&device), "cudaGetDevice"); !status) return status;
    if (auto status = check(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount,
                                                   device), "cudaDeviceGetAttribute");
        !status) return status;
    // The list kernels stride over their counts; two blocks per multiprocessor cover a
    // long list and leave a short one with little to launch.
    grid_ = 2 * static_cast<std::uint32_t>(processors);
  }
  const std::size_t n = capacity;
  const auto mask_words = n / 32 + 1;
  // Resub has only one frontier. Its first sweeps can scan fanins, so
  // the index is needed only when a cascade continues on the host.
  deferred_index_ = deferred_index;
  // Every restart begins without an index. A zero pool also tells sync()
  // that a deferred sweep still needs its first build.
  indexed_ = 0;
  index_edges_ = 0;
  pool_ = 0;
  const auto arrays = kCounterWords + 6 * n + 3 * mask_words + (5 * n + 3) / 4;
  index_offset_ = deferred_index_ ? 0 : arrays;
  const std::size_t max_edges = 2 * (n - first_and_) + po_count_;
  index_words_ = (n + 1) + max_edges + n + 2 * (max_edges / 4 + 1);
  scan_bytes_ = 0;
  if (auto status = check(cub::DeviceScan::InclusiveSum(
                              nullptr, scan_bytes_, static_cast<const std::uint32_t*>(nullptr),
                              static_cast<std::uint32_t*>(nullptr), capacity_),
                          "size follow-up user scan"); !status) return status;
  // CUB wants its workspace on a 256-byte boundary.
  scan_offset_ = (index_offset_ + index_words_ + 63) / 64 * 64;
  const auto words = deferred_index_ ? arrays : scan_offset_ + (scan_bytes_ + 3) / 4;
  if (auto status = words_.reserve_released(words); !status) return status;
  const auto p = view();
  if (auto status = check(cudaMemsetAsync(p.gone, 0, 3 * mask_words * sizeof(*p.gone)),
                          "clear follow-up masks"); !status) return status;
  if (auto status = check(cudaMemsetAsync(p.fresh, 0, 5 * n), "clear follow-up marks"); !status)
    return status;
  fu_begin<<<blocks(count_), kBlockSize>>>(p, analysis, info, count_);
  if (auto status = check(cudaGetLastError(), "start follow-up rounds"); !status) return status;
  if (deferred_index_) return {};
  return build_users(nullptr, analysis.fanout);
}

Status Followup::enqueue_frontier(std::uint32_t device_roots, cudaStream_t stream) {
  const auto p = view();
  fu_round_begin<<<1, 1, 0, stream>>>(p);
  if (first_ || deferred_index_) {
    // A deferred sweep sets marks without maintaining a changed-node list.
    // A repeat listing must scan the marks even if the index was built mid-sweep.
    first_ = false;
    fu_seed<<<blocks(count_), kBlockSize, 0, stream>>>(p, count_);
    if (const auto ands = count_ - first_and_; ands) {
      for (unsigned hop = 0; hop < kHops; ++hop)
        fu_spread<<<blocks(ands), kBlockSize, 0, stream>>>(p, count_);
    }
    fu_list<<<blocks(count_), kBlockSize, 0, stream>>>(p, count_);
  } else {
    fu_seed_listed<<<grid_, kBlockSize, 0, stream>>>(p);
    for (unsigned hop = 0; hop < kHops; ++hop)
      fu_hop<<<grid_, kBlockSize, 0, stream>>>(p, hop);
    fu_list_walk<<<grid_, kBlockSize, 0, stream>>>(p);
  }
  fu_listed<<<1, 1, 0, stream>>>(p, device_roots, posted_);
  ++listings_;
  return check(cudaGetLastError(), "list follow-up roots");
}

Status Followup::enqueue_carry_found(cudaStream_t stream) {
  if (deferred_index_) return {};
  fu_carry_found<<<grid_, kBlockSize, 0, stream>>>(view());
  return check(cudaGetLastError(), "carry follow-up candidates");
}

Status Followup::enqueue_sweep(unsigned wave, cudaStream_t stream) {
  const auto p = view();
  fu_gather<<<grid_, kBlockSize, 0, stream>>>(p, wave & 1u);
  fu_move<<<grid_, kBlockSize, 0, stream>>>(p, wave & 1u);
  return check(cudaGetLastError(), "move follow-up uses");
}

Status Followup::enqueue_remove(const std::uint32_t* winners, cudaStream_t stream) {
  const auto p = view();
  fu_remove<<<grid_, kBlockSize, 0, stream>>>(p);
  fu_round_end<<<1, 1, 0, stream>>>(p, winners);
  return check(cudaGetLastError(), "remove follow-up nodes");
}

Status Followup::enqueue_commit(const ReplacementRecord* records, const std::uint32_t* selected,
                                NodeId local_base, unsigned sweeps, cudaStream_t stream) {
  const auto p = view();
  fu_need<<<grid_, kBlockSize, 0, stream>>>(p, records, selected);
  fu_create<<<grid_, kBlockSize, 0, stream>>>(p, records, selected, local_base, p.walk);
  fu_redirect<<<grid_, kBlockSize, 0, stream>>>(p, records, selected, p.walk);
  if (auto status = check(cudaGetLastError(), "create follow-up replacements"); !status)
    return status;
  for (wave_ = 0; wave_ < sweeps; ++wave_) {
    if (auto status = enqueue_sweep(wave_, stream); !status) return status;
  }
  fu_sweep_check<<<1, 1, 0, stream>>>(p, wave_ & 1u, selected);
  return enqueue_remove(&p.c->winners, stream);
}

Status Followup::sync(cudaStream_t stream) {
  Counters c;
  if (auto status = copy_and_wait(&c, view().c, sizeof(c), cudaMemcpyDeviceToHost, stream);
      !status) return status;
  if (c.broken) return std::unexpected("GPU follow-up found a broken redirection or hash chain");
  if (c.overflow) return std::unexpected("GPU follow-up exceeded its node or hash capacity");
  count_ = c.count;
  live_ands_ = c.live;
  active_ = c.active;
  stop_ = c.stop;
  need_ = c.need;
  sweeping_ = c.sweeping;
  hash_full_ = c.room;
  host_evaluate_ = c.evaluate;
  edited_ = c.rounds != 0;
  counts_ = {c.rounds, c.committed, c.dropped, c.created, c.killed};
  if (deferred_index_ && sweeping_ && !pool_) {
    // Selection and the first waves have finished. The winning records
    // live separately, so the claims can now hold the sweep index.
    if (auto status = deferred_index_->reserve_released(scan_offset_ + (scan_bytes_ + 3) / 4);
        !status) return status;
    if (auto status = build_users(stream, nullptr); !status) return status;
  } else if (!deferred_index_ && c.relink && (stop_ & kStopHost) && !sweeping_) {
    // The pool ran out. Index the graph as it is now and go on.
    if (auto status = build_users(stream, nullptr); !status) return status;
  }
  return {};
}

Status Followup::resume(cudaStream_t stream) {
  const auto p = view();
  for (auto* word : {&p.c->stop, &p.c->sweeping, &p.c->room, &p.c->evaluate}) {
    if (auto status = check(cudaMemsetAsync(word, 0, sizeof(*word), stream),
                            "resume follow-up rounds"); !status) return status;
  }
  stop_ = 0;
  // Nothing is in flight after a sync, so the host clears its copy directly.
  *posted_ = 0;
  sweeping_ = hash_full_ = host_evaluate_ = false;
  return {};
}

Status Followup::wait_listed(std::uint32_t behind, cudaStream_t stream) const {
  const auto* posted = static_cast<volatile const std::uint32_t*>(posted_);
  // The listing kernels post in order, so the wait ends once the stream has run them all;
  // an idle or failed stream ends it as well.
  while (posted[0] == 0 && posted[1] + behind < listings_) {
    const auto state = cudaStreamQuery(stream);
    if (state == cudaSuccess) break;
    if (state != cudaErrorNotReady) return check(state, "wait for follow-up rounds");
  }
  return {};
}

Status Followup::finish_commit(cudaStream_t stream) {
  const auto p = view();
  const auto* winners = &p.c->winners;
  // A wave with work left redirects a node no earlier wave did, so the waves end within
  // the node slots.
  for (std::uint32_t waves = 0; sweeping_; ++waves) {
    if (waves > capacity_) return std::unexpected("GPU follow-up sweeps did not settle");
    if (auto status = resume(stream); !status) return status;
    if (auto status = enqueue_sweep(wave_++, stream); !status) return status;
    fu_sweep_check<<<1, 1, 0, stream>>>(p, wave_ & 1u, nullptr);
    if (auto status = sync(stream); !status) return status;
    if (stop_ & ~kStopHost) return std::unexpected("GPU follow-up sweep stopped unexpectedly");
  }
  if (auto status = resume(stream); !status) return status;
  if (auto status = enqueue_remove(winners, stream); !status) return status;
  return sync(stream);
}

Status Followup::finish(WordBuffer& scratch, WordBuffer& output, AigView& view_out,
                        WordBuffer* info) {
  const auto p = view();
  const auto ands = count_ - first_and_;
  const NodeId nodes = first_and_ + live_ands_;
  // Keep the graph's allocated slots and grow only if the selected records
  // still need more after the dead nodes are removed.
  const auto slots = static_cast<std::uint64_t>(fanin1_ - fanin0_);
  const auto capacity = info ? std::max(slots, nodes + need_) : nodes;
  if (capacity > kLitInvalid / 2)
    return std::unexpected("GPU follow-up graph exceeds the AIG literal range");
  if (auto status = output.reserve_released(2 * capacity + po_count_); !status) return status;
  auto* first = output.data();
  auto* second = first + capacity;
  auto* pos = second + capacity;
  // The per-node arrays of the rounds are free now.
  auto* keys = p.walk;
  auto* keys_out = p.redir;
  auto* ids = p.fan;
  auto* sorted = p.changed;
  auto* order = p.lvl;
  if (info) {
    if (auto status = info->reserve(nodes); !status) return status;
  }
  if (ands) {
    std::uint32_t depth = 0;
    if (auto status = copy_and_wait(&depth, depth_, sizeof(depth), cudaMemcpyDeviceToHost, nullptr);
        !status) return status;
    // Levels fall along every edge, so a stable sort by level is a topological order.
    const auto dead_key = depth + 1;
    const auto bits = static_cast<int>(std::bit_width(dead_key));
    fu_level_keys<<<blocks(ands), kBlockSize>>>(p, count_, dead_key, keys, ids);
    if (auto status = check(cudaGetLastError(), "follow-up sort keys"); !status) return status;
    std::size_t bytes = 0;
    if (auto status = check(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, keys_out, ids,
                                                           sorted, ands, 0, bits),
                            "size follow-up sort"); !status) return status;
    if (auto status = scratch.reserve((bytes + 3) / 4); !status) return status;
    if (auto status = check(cub::DeviceRadixSort::SortPairs(scratch.data(), bytes, keys, keys_out,
                                                           ids, sorted, ands, 0, bits),
                            "sort follow-up nodes"); !status) return status;
  }
  fu_place<<<blocks(std::max(first_and_, live_ands_)), kBlockSize>>>(sorted, order, first_and_,
                                                                   live_ands_);
  fu_renumber<<<blocks(std::max(nodes, po_count_)), kBlockSize>>>(p, sorted, order, live_ands_,
                                                                first, second, pos);
  if (info) {
    fu_unchanged<<<blocks(nodes), kBlockSize>>>(nodes, info->data());
    if (active_) fu_carry<<<blocks(active_), kBlockSize>>>(p, order, active_, info->data());
  }
  if (auto status = check(cudaGetLastError(), "renumber follow-up graph"); !status) return status;
  view_out = {first, second, pos, nodes, first_and_, po_count_};
  return check(cudaStreamSynchronize(nullptr), "renumber follow-up graph");
}

}  // namespace aig::gpu::detail
