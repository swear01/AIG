#include "followup.cuh"

#include <algorithm>
#include <bit>

#include <cub/device/device_radix_sort.cuh>

namespace aig::gpu::detail {
namespace {

constexpr std::uint32_t kDead = 0xffffffffu;  // fanout word of a node claimed for removal
constexpr NodeId kNoNode = ~NodeId{0};
constexpr unsigned kMaxLocal = std::extent_v<decltype(ReplacementRecord::ands)> / 2;
// The evaluations compare a fanout count with 1 and with 2, so a count that stays above
// them reads the same to every root.
constexpr std::uint32_t kFanoutCompared = 2;

struct Counters {
  std::uint32_t count;     // node slots handed out
  std::uint32_t created, killed, dropped, moved, dead, active, keys, overflow, need, bad;
  std::uint32_t pad[5];
};
constexpr std::size_t kCounterWords = sizeof(Counters) / sizeof(std::uint32_t);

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
  std::uint32_t* old;    // fanout when the roots were last listed
  Lit* redir;            // where the users of a removed node go; a stack link once it is dead
  std::uint32_t* gone;   // one bit per node with a redirection
  NodeId* list;          // active roots, then the outputs of the winners
  NodeId* dead;          // nodes that merged into another during a commit
  std::uint8_t* fresh;   // node is new or has new fanins
  std::uint8_t* touched; // fanout set changed
  std::uint8_t* root;    // selected for replacement in this round
  std::uint8_t* found;   // the last evaluation found a candidate here
  std::uint8_t* dist;    // hops left from a changed node
  Counters* c;
  HashView hash;
  NodeId first_and;
  std::uint32_t po_count, capacity;
  unsigned hops;  // how far above a change a root is listed

  __device__ bool live(NodeId id) const { return fanin0[id] != kLitInvalid; }
  __device__ bool is_gone(NodeId id) const { return (gone[id >> 5] >> (id & 31u)) & 1u; }
  __device__ void redirect(NodeId id, Lit to) const {
    redir[id] = to;
    // A reader that sees the bit must also see the target.
    __threadfence();
    atomicOr(gone + (id >> 5), 1u << (id & 31u));
    atomicAdd(&c->moved, 1u);
  }
  __device__ Lit resolve(Lit lit) const {
    while (is_gone(lit >> 1)) lit = redir[lit >> 1] ^ (lit & 1u);
    return lit;
  }

  // A removed node keeps its key with an empty ID, so probes continue past it and a
  // later node with the same fanins takes the slot again.
  __device__ void forget(Lit a, Lit b, NodeId node) const {
    const auto key = HashView::key(min(a, b), max(a, b));
    for (auto s = hash.slot(key);; s = (s + 1) & hash.mask) {
      const auto at = hash.keys[s];
      if (at == kEmpty) return;
      if (at == key) {
        atomicCAS(hash.ids + s, node, kNoNode);
        return;
      }
    }
  }

  // The slot of (a, b), claimed if the key is new. kNoNode when the table is full.
  __device__ std::size_t slot_of(Lit x, Lit y) const {
    const auto key = HashView::key(min(x, y), max(x, y));
    for (auto s = hash.slot(key);; s = (s + 1) & hash.mask) {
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
  }

  // The node that holds (a, b) once this returns: `mine` if no live node had them.
  __device__ NodeId claim(Lit a, Lit b, NodeId mine) const {
    const auto s = slot_of(a, b);
    if (s == kNoNode) return kNoNode;
    for (;;) {
      const auto prior = atomicCAS(hash.ids + s, kNoNode, mine);
      if (prior == kNoNode) return mine;
      // A replaced root still holds its key, and its replacement may be built on `mine`,
      // so `mine` takes the key and does not merge into the root.
      if (!is_gone(prior)) return prior;
      if (atomicCAS(hash.ids + s, prior, mine) == prior) return mine;
    }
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
      old[spare] = 0;
      fresh[spare] = 1;
      // Whoever finds the node in the table must also find its fields.
      __threadfence();
      owner = atomicCAS(hash.ids + s, kNoNode, spare);
      if (owner == kNoNode) {
        owner = spare;
        spare = 0;
        atomicAdd(fan + (a >> 1), 1u);
        atomicAdd(fan + (b >> 1), 1u);
        touched[a >> 1] = 1;
        touched[b >> 1] = 1;
        atomicAdd(&c->created, 1u);
        return owner << 1;
      }
    }
    // The same fanins give the same level, so the lower bound holds for both.
    atomicMin(lvl + owner, level);
    return owner << 1;
  }
};

namespace {

using View = Followup::View;

__global__ void fu_begin(View p, AnalysisView a, const std::uint32_t* info, std::uint32_t count) {
  const auto node = thread_index();
  if (node == 0) {
    auto* words = reinterpret_cast<std::uint32_t*>(p.c);
    for (unsigned w = 0; w < kCounterWords; ++w) words[w] = 0;
    p.c->count = count;
    p.c->keys = count - p.first_and;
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
  p.old[node] = merged ? 0 : changed ? min(before, fanout) : fanout;
  p.fresh[node] = !same || (word & kInfoTarget);
  p.found[node] = same && (word & kInfoCarry);
  if (changed) p.touched[node] = 1;
  if (!same) {
    p.touched[p.fanin0[node] >> 1] = 1;
    p.touched[p.fanin1[node] >> 1] = 1;
  }
}

__global__ void fu_seed(View p, std::uint32_t count) {
  const NodeId node = thread_index();
  if (node >= count) return;
  // An input is never removed with a root, so its count only matters as a new fanin.
  const bool seed = p.live(node) &&
      (p.fresh[node] || (node >= p.first_and && p.touched[node] &&
                         min(p.fan[node], p.old[node]) <= kFanoutCompared));
  p.dist[node] = seed ? p.hops + 1 : 0;
}

// One fanout hop. Levels are tightened where the graph changed.
__global__ void fu_spread(View p, std::uint32_t count) {
  const NodeId node = p.first_and + thread_index();
  if (node >= count || !p.live(node)) return;
  const NodeId a = p.fanin0[node] >> 1, b = p.fanin1[node] >> 1;
  const unsigned below = max(p.dist[a], p.dist[b]);
  if (below < 2) return;
  if (below - 1 > p.dist[node]) p.dist[node] = static_cast<std::uint8_t>(below - 1);
  const auto level = 1 + max(p.lvl[a], p.lvl[b]);
  if (level < p.lvl[node]) p.lvl[node] = level;
}

// Lists the roots and clears the marks, which the next evaluation and commit set again.
__global__ void fu_list(View p, std::uint32_t count) {
  const NodeId node = thread_index();
  if (node >= count) return;
  if (node >= p.first_and && p.live(node) && p.fan[node] != 0 && (p.dist[node] || p.found[node]))
    p.list[atomicAdd(&p.c->active, 1u)] = node;
  for (auto* marks : {p.fresh, p.touched, p.root, p.found, p.dist}) {
    if (marks[node]) marks[node] = 0;
  }
  if (p.old[node] != p.fan[node]) p.old[node] = p.fan[node];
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

__global__ void fu_need(View p, const ReplacementRecord* records, std::uint32_t winners) {
  const auto w = thread_index();
  if (w < winners && records[w].and_count) atomicAdd(&p.c->need, records[w].and_count);
}

__global__ void fu_create(View p, const ReplacementRecord* records, std::uint32_t winners,
                          NodeId base, Lit* outs) {
  const auto w = thread_index();
  if (w >= winners) return;
  const auto& rec = records[w];
  const auto root = rec.match.root;
  outs[w] = kLitInvalid;
  if (rec.match.gain <= 0 || rec.and_count > kMaxLocal || root < p.first_and || root >= base ||
      !p.live(root)) return;
  Lit local[kMaxLocal]{};
  NodeId spare = 0;
  const auto operand = [&](Lit lit) {
    const auto id = lit >> 1;
    return id < base ? lit : local[id - base] ^ (lit & 1u);
  };
  for (std::uint32_t i = 0; i < rec.and_count; ++i)
    local[i] = p.intern(operand(rec.ands[2 * i]), operand(rec.ands[2 * i + 1]), spare);
  const Lit out = operand(rec.output);
  if (spare) p.fanin0[spare] = kLitInvalid;
  if ((out >> 1) == root) return;
  outs[w] = out;
  p.root[root] = 1;
}

// Two selected roots can name each other as their replacement. The one that is lower in
// (level, ID) keeps its place, so every chain of redirections ends.
__global__ void fu_redirect(View p, const ReplacementRecord* records, std::uint32_t winners,
                            NodeId base, const Lit* outs) {
  const auto w = thread_index();
  if (w >= winners) return;
  const auto out = outs[w];
  if (out == kLitInvalid) {
    atomicAdd(&p.c->dropped, 1u);
    return;
  }
  const auto root = records[w].match.root;
  const NodeId to = out >> 1;
  if (to >= p.first_and && to < base && p.root[to]) {
    const auto there = p.lvl[to], here = p.lvl[root];
    if (there > here || (there == here && to > root)) {
      atomicAdd(&p.c->dropped, 1u);
      return;
    }
  }
  p.redirect(root, out);
}

// Moves every use of a redirected node. A user whose new fanins already exist merges into
// that node and is redirected in turn, which the next sweep picks up.
__global__ void fu_sweep(View p, std::uint32_t count) {
  const auto i = thread_index();
  if (i < p.po_count) {
    const Lit lit = p.pos[i];
    if (p.is_gone(lit >> 1)) {
      const Lit to = p.resolve(lit);
      p.pos[i] = to;
      atomicSub(p.fan + (lit >> 1), 1u);
      atomicAdd(p.fan + (to >> 1), 1u);
      p.touched[to >> 1] = 1;
    }
  }
  const NodeId node = i;
  if (node < p.first_and || node >= count || !p.live(node) || p.is_gone(node)) return;
  const Lit a = p.fanin0[node], b = p.fanin1[node];
  const bool move_a = p.is_gone(a >> 1), move_b = p.is_gone(b >> 1);
  if (!move_a && !move_b) return;
  const Lit to_a = move_a ? p.resolve(a) : a, to_b = move_b ? p.resolve(b) : b;
  p.forget(a, b, node);
  const auto move = [&](Lit from, Lit to) {
    atomicSub(p.fan + (from >> 1), 1u);
    atomicAdd(p.fan + (to >> 1), 1u);
    p.touched[to >> 1] = 1;
  };
  if (move_a) move(a, to_a);
  if (move_b) move(b, to_b);
  const Lit lo = min(to_a, to_b), hi = max(to_a, to_b);
  // The node keeps one reference per fanin slot until it is removed.
  p.fanin0[node] = lo;
  p.fanin1[node] = hi;
  Lit to = kLitInvalid;
  if (lo == 0 || (lo ^ 1u) == hi) {
    to = 0;
  } else if (lo == 1 || lo == hi) {
    to = hi;
  } else {
    const auto owner = p.claim(lo, hi, node);
    if (owner == kNoNode) return;
    if (owner != node) {
      to = owner << 1;
      atomicMin(p.lvl + owner, p.lvl[node]);
    }
  }
  if (to == kLitInvalid) {
    p.fresh[node] = 1;
    const auto level = 1 + max(p.lvl[lo >> 1], p.lvl[hi >> 1]);
    if (level < p.lvl[node]) p.lvl[node] = level;
    return;
  }
  p.redirect(node, to);
  p.dead[atomicAdd(&p.c->dead, 1u)] = node;
}

// Removes the nodes left without a use, and below them every node that loses its last one.
__global__ void fu_remove(View p, const ReplacementRecord* records, std::uint32_t winners,
                          std::uint32_t dead, NodeId base, std::uint32_t count) {
  const auto i = thread_index();
  NodeId seed;
  if (i < winners) {
    seed = records[i].match.root;
    if (seed < p.first_and || seed >= base || !p.is_gone(seed)) return;
  } else if (i < winners + dead) {
    seed = p.dead[i - winners];
  } else {
    seed = base + (i - winners - dead);
    if (seed >= count) return;
  }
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
      p.touched[f] = 1;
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
  auto* arrays = words + kCounterWords;
  // The mark bytes follow the redirection bits in the same allocation.
  auto* flags = reinterpret_cast<std::uint8_t*>(arrays + 6 * n + n / 32 + 1);
  return {fanin0_, fanin1_, pos_, arrays, arrays + n, arrays + 2 * n, arrays + 3 * n,
          arrays + 6 * n, arrays + 4 * n, arrays + 5 * n,
          flags, flags + n, flags + 2 * n, flags + 3 * n, flags + 4 * n,
          reinterpret_cast<Counters*>(words), hash_, first_and_, po_count_, capacity_, hops_};
}

FollowupInput Followup::input() const {
  const auto p = view();
  return {{fanin0_, fanin1_, pos_, count_, first_and_, po_count_},
          {p.fan, p.lvl, nullptr, depth_, count_}, p.list, active_, p.found, capacity_};
}

Status Followup::fits(const ReplacementRecord* records, std::uint32_t winners, bool& fits) {
  const auto p = view();
  if (auto status = check(cudaMemsetAsync(&p.c->need, 0, sizeof(p.c->need)),
                          "clear follow-up node demand"); !status) return status;
  fu_need<<<blocks(winners), kBlockSize>>>(p, records, winners);
  if (auto status = check(cudaGetLastError(), "count follow-up nodes"); !status) return status;
  std::uint32_t need = 0;
  if (auto status = copy_and_wait(&need, &p.c->need, sizeof(need), cudaMemcpyDeviceToHost,
                                  nullptr); !status) return status;
  fits = need <= capacity_ - count_;
  return {};
}

Status Followup::broken_edges(std::uint32_t& edges) const {
  const auto p = view();
  if (auto status = check(cudaMemsetAsync(&p.c->bad, 0, sizeof(p.c->bad)),
                          "clear follow-up edge check"); !status) return status;
  if (count_ > first_and_) fu_check<<<blocks(count_ - first_and_), kBlockSize>>>(p, count_);
  if (auto status = check(cudaGetLastError(), "check follow-up edges"); !status) return status;
  return copy_and_wait(&edges, &p.c->bad, sizeof(edges), cudaMemcpyDeviceToHost, nullptr);
}

Status Followup::make_room() {
  // A round adds fewer keys than there are ANDs: one per new AND, of which there are
  // fewer than removed ones, and one per rewired node that stays.
  if (std::uint64_t{hash_keys_} + live_ands_ + 2 <= hash_.mask) return {};
  const auto p = view();
  const auto slots = hash_.mask + 1;
  if (auto status = check(cudaMemsetAsync(hash_.keys, 0xff, slots * sizeof(HashKey)),
                          "clear follow-up hash"); !status) return status;
  if (auto status = check(cudaMemsetAsync(hash_.ids, 0xff, slots * sizeof(NodeId)),
                          "clear follow-up hash"); !status) return status;
  if (auto status = check(cudaMemsetAsync(&p.c->keys, 0, sizeof(p.c->keys)),
                          "clear follow-up hash"); !status) return status;
  fu_rehash<<<blocks(count_ - first_and_), kBlockSize>>>(p, count_);
  if (auto status = check(cudaGetLastError(), "rebuild follow-up hash"); !status) return status;
  hash_keys_ = live_ands_;
  return {};
}

Status Followup::discard() {
  return words_.discard();
}

Status Followup::begin(Lit* fanin0, Lit* fanin1, Lit* pos, AigView graph, std::uint32_t capacity,
                       AnalysisView analysis, const std::uint32_t* info, HashView hash) {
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
  hash_keys_ = live_ands_;
  active_ = 0;
  edited_ = false;
  counts_ = {};
  const std::size_t n = capacity;
  const auto mask_words = n / 32 + 1;
  if (auto status = words_.reserve_released(kCounterWords + 6 * n + mask_words + (5 * n + 3) / 4);
      !status) return status;
  const auto p = view();
  if (auto status = check(cudaMemsetAsync(p.gone, 0, mask_words * sizeof(*p.gone)),
                          "clear follow-up redirections"); !status) return status;
  if (auto status = check(cudaMemsetAsync(p.fresh, 0, 5 * n), "clear follow-up marks"); !status)
    return status;
  fu_begin<<<blocks(count_), kBlockSize>>>(p, analysis, info, count_);
  return check(cudaGetLastError(), "start follow-up rounds");
}

Status Followup::frontier(std::uint32_t& active) {
  const auto p = view();
  const auto ands = count_ - first_and_;
  if (auto status = check(cudaMemsetAsync(&p.c->active, 0, sizeof(p.c->active)),
                          "clear follow-up root count"); !status) return status;
  if (ands) {
    fu_seed<<<blocks(count_), kBlockSize>>>(p, count_);
    for (unsigned hop = 0; hop < p.hops; ++hop) fu_spread<<<blocks(ands), kBlockSize>>>(p, count_);
    fu_list<<<blocks(count_), kBlockSize>>>(p, count_);
  }
  if (auto status = check(cudaGetLastError(), "list follow-up roots"); !status) return status;
  if (auto status = copy_and_wait(&active_, &p.c->active, sizeof(active_),
                                  cudaMemcpyDeviceToHost, nullptr); !status) return status;
  active = active_;
  return {};
}

Status Followup::commit(const ReplacementRecord* records, std::uint32_t winners, bool& shrank) {
  shrank = false;
  if (!winners) return {};
  const auto p = view();
  const NodeId base = count_;
  edited_ = true;
  Counters before;
  if (auto status = copy_and_wait(&before, p.c, sizeof(before), cudaMemcpyDeviceToHost, nullptr);
      !status) return status;
  // The active roots were consumed by the evaluation; the list now holds the outputs.
  auto* outs = p.list;
  fu_create<<<blocks(winners), kBlockSize>>>(p, records, winners, base, outs);
  fu_redirect<<<blocks(winners), kBlockSize>>>(p, records, winners, base, outs);
  if (auto status = check(cudaGetLastError(), "create follow-up replacements"); !status)
    return status;
  Counters now;
  const auto read = [&] {
    return copy_and_wait(&now, p.c, sizeof(now), cudaMemcpyDeviceToHost, nullptr);
  };
  if (auto status = read(); !status) return status;
  for (auto moved = before.moved; now.moved != moved && !now.overflow;) {
    moved = now.moved;
    fu_sweep<<<blocks(std::max(now.count, po_count_)), kBlockSize>>>(p, now.count);
    if (auto status = check(cudaGetLastError(), "move follow-up uses"); !status) return status;
    if (auto status = read(); !status) return status;
  }
  if (now.overflow) return std::unexpected("GPU follow-up exceeded its node or hash capacity");
  const auto dead = now.dead - before.dead;
  const auto seeds = winners + dead + (now.count - base);
  fu_remove<<<blocks(seeds), kBlockSize>>>(p, records, winners, dead, base, now.count);
  if (auto status = check(cudaGetLastError(), "remove follow-up nodes"); !status) return status;
  if (auto status = check(cudaMemsetAsync(&p.c->dead, 0, sizeof(p.c->dead)),
                          "clear follow-up merge list"); !status) return status;
  if (auto status = read(); !status) return status;
  const auto created = now.created - before.created, killed = now.killed - before.killed;
  count_ = now.count;
  hash_keys_ = now.keys;
  shrank = killed > created;
  live_ands_ = live_ands_ + created - killed;
  ++counts_.rounds;
  counts_.dropped += now.dropped - before.dropped;
  counts_.committed += winners - (now.dropped - before.dropped);
  counts_.created += created;
  counts_.removed += killed;
  return {};
}

Status Followup::finish(WordBuffer& scratch, WordBuffer& output, AigView& view_out,
                        WordBuffer* info) {
  const auto p = view();
  const auto ands = count_ - first_and_;
  const NodeId nodes = first_and_ + live_ands_;
  // More rounds on the result fit when it has a slot for every AND they could add,
  // which is fewer than they remove.
  const std::size_t capacity = std::size_t{nodes} + (info ? live_ands_ : 0);
  if (auto status = output.reserve_released(2 * capacity + po_count_); !status) return status;
  auto* first = output.data();
  auto* second = first + capacity;
  auto* pos = second + capacity;
  // The per-node arrays of the rounds are free now.
  auto* keys = p.old;
  auto* keys_out = p.redir;
  auto* ids = p.fan;
  auto* sorted = p.dead;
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
