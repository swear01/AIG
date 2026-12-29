// Depth-oriented restructuring by balanced sums of products over 4-input cuts, after
// Mishchenko et al., "Delay Optimization Using SOP Balancing", ICCAD 2011.
//
//   cuts and fastest arrivals (forward walk) -> two covers (reverse, forward, reverse walks)
//        -> replacements of the cheaper cover -> commit
//
// The forward walk enumerates its own 4-input cuts and ranks them by arrival, as a
// delay-oriented mapper does. The table rewrite enumerates ranks cuts for area (leaves of
// high fanout) and reached 1 to 3 levels less on ethernet, netcard and b19.
//
// A candidate structure of a node is its plain AND, or the irredundant sum of products of
// one of its stored cuts (or of the complement), each product and the sum built as a tree
// that joins the two earliest signals first. The forward walk gives every node the earliest
// arrival any of its candidates reaches when the cut leaves arrive at theirs. The best
// output arrival plus `relax`, at most the input depth, becomes the required time of every
// output, and two covers meet it:
//
//   required:  from the outputs down, a node keeps its AND when that meets its required
//              time and otherwise takes the candidate of least area flow that does. The
//              leaves of the chosen tree get the required time less their depth in it.
//   recovered: the required times of the cover where every node takes its fastest
//              candidate, then from the inputs up each node keeps its AND when its fanins'
//              actual arrivals meet that time and otherwise takes the candidate of least
//              area flow that does (the area recovery of a delay-oriented mapper).
//
// The first changes few nodes and pays for depth where the time is short; the second
// restructures where a deep cut is cheaper than pushing the requirement down. Neither is
// better on every graph, so both are built and the one with fewer ANDs is committed. The
// cover is built exactly as evaluated, so the depth bound holds by construction; the commit
// checks it again.
#include "gpu/rewrite.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <vector>

#include "commit.cuh"
#include "rwr/rwr.hpp"
#include "internal.cuh"
#include "sopbalance.cuh"
#include "tiles.cuh"

namespace aig::gpu {
namespace {

using detail::blocks;
using detail::DeviceAtomic;
using detail::kBlockSize;
using detail::thread_index;
using Clock = std::chrono::steady_clock;

std::uint64_t ns_since(Clock::time_point t) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
}

std::unexpected<Error> backend_error(const Status& status) {
  return std::unexpected(Error{ErrorCode::kUnsupported, status.error()});
}

std::unexpected<Error> invalid(std::string message) {
  return std::unexpected(Error{ErrorCode::kInvalidGraph, std::move(message)});
}

Status launched(const char* kernel) { return detail::check(cudaGetLastError(), kernel); }

constexpr std::uint32_t kUnset = ~0u;   // arrival not known yet
constexpr std::uint32_t kFree = ~0u;    // no required time: the node is not in the cover
constexpr std::uint8_t kAbsent = 0xff;  // a leaf the tree does not read
// A replacement holds at most this many ANDs; larger covers are not candidates.
constexpr unsigned kMaxLocal = rwr::kMaxSubgraphNodes;
constexpr std::uint32_t kTruthOne = 0xffff;

// ---- the sum-of-products table ---------------------------------------------------------
// Entry t lists the cubes of an irredundant cover of t, one byte each: bits 0..3 the
// variables it reads, bits 4..7 which of them are positive. A zero byte ends the list. The
// constant one (one cube without literals) is the only cover with an empty cube and is
// recognized by its truth table.

struct Cube {
  unsigned mask, positive;
};

constexpr std::uint16_t kVariable[4] = {0xAAAA, 0xCCCC, 0xF0F0, 0xFF00};

// Minato-Morreale: a cover of some function between lower and upper. Returns that function.
unsigned isop(unsigned lower, unsigned upper, int var, std::vector<Cube>& out) {
  if (!lower) return 0;
  if (upper == 0xffff) {
    out.push_back({0, 0});
    return 0xffff;
  }
  for (; var >= 0; --var) {
    const unsigned shift = 1u << var;
    const unsigned outside = ~kVariable[var] & 0xffffu;
    if ((((lower >> shift) ^ lower) & outside) || (((upper >> shift) ^ upper) & outside)) break;
  }
  const unsigned shift = 1u << var;
  const unsigned negative = ~kVariable[var] & 0xffffu;
  auto replicate = [&](unsigned half) { return (half | (half << shift)) & 0xffffu; };
  const unsigned lower0 = replicate(lower & negative), lower1 = replicate((lower >> shift) & negative);
  const unsigned upper0 = replicate(upper & negative), upper1 = replicate((upper >> shift) & negative);
  const auto begin0 = out.size();
  const unsigned r0 = isop(lower0 & ~upper1 & 0xffffu, upper0, var - 1, out);
  const auto begin1 = out.size();
  const unsigned r1 = isop(lower1 & ~upper0 & 0xffffu, upper1, var - 1, out);
  const auto begin2 = out.size();
  const unsigned r2 = isop(((lower0 & ~r0) | (lower1 & ~r1)) & 0xffffu, upper0 & upper1, var - 1, out);
  for (auto i = begin0; i < begin1; ++i) out[i].mask |= 1u << var;
  for (auto i = begin1; i < begin2; ++i) {
    out[i].mask |= 1u << var;
    out[i].positive |= 1u << var;
  }
  return ((r0 & negative) | (r1 & kVariable[var]) | r2) & 0xffffu;
}

std::vector<unsigned long long> build_table() {
  std::vector<unsigned long long> table(1u << 16, 0);
  std::vector<Cube> cubes;
  for (unsigned t = 0; t < kTruthOne; ++t) {
    cubes.clear();
    isop(t, t, 3, cubes);
    // Four variables never need more than eight cubes.
    unsigned long long packed = 0;
    for (std::size_t i = 0; i < cubes.size() && i < 8; ++i)
      packed |= static_cast<unsigned long long>(cubes[i].mask | (cubes[i].positive << 4)) << (8 * i);
    table[t] = cubes.size() <= 8 ? packed : 0;
  }
  return table;
}

// ---- balanced trees ---------------------------------------------------------------------

struct Signal {
  std::uint32_t time;
  std::uint8_t depth[kMaxCutLeaves];  // levels between each leaf and this signal
  Lit lit;
};

struct Emitter {
  Lit* ands;
  NodeId base;
  unsigned count;
  __device__ Lit make(Lit a, Lit b) {
    ands[2 * count] = a;
    ands[2 * count + 1] = b;
    return (base + count++) << 1;
  }
};

// Joins the two earliest signals until one is left. An OR is the complement of the AND of
// the complements.
template <bool Emit>
__device__ Signal join(Signal* items, unsigned n, bool is_or, Emitter* emitter) {
  while (n > 1) {
    unsigned first = 0;
    for (unsigned i = 1; i < n; ++i)
      if (items[i].time < items[first].time) first = i;
    Signal x = items[first];
    items[first] = items[n - 1];
    unsigned second = 0;
    for (unsigned i = 1; i < n - 1; ++i)
      if (items[i].time < items[second].time) second = i;
    Signal y = items[second];
    items[second] = items[n - 2];
    Signal joined;
    joined.time = max(x.time, y.time) + 1;
    for (unsigned k = 0; k < kMaxCutLeaves; ++k) {
      const auto deeper = x.depth[k] == kAbsent ? y.depth[k]
                          : y.depth[k] == kAbsent ? x.depth[k]
                                                  : max(x.depth[k], y.depth[k]);
      joined.depth[k] = deeper == kAbsent ? kAbsent : static_cast<std::uint8_t>(deeper + 1);
    }
    joined.lit = 0;
    if constexpr (Emit) {
      joined.lit = is_or ? emitter->make(x.lit ^ 1u, y.lit ^ 1u) ^ 1u : emitter->make(x.lit, y.lit);
    }
    items[n - 2] = joined;
    --n;
  }
  return items[0];
}

struct Tree {
  std::uint32_t delay = kUnset;  // kUnset: not a candidate
  std::uint32_t area = 0;
  bool negated = false;
  std::uint8_t depth[kMaxCutLeaves];
  Lit output = 0;
};

__device__ unsigned cover_area(unsigned long long cubes) {
  // Products use one fewer AND than literals, and the sum joins the products.
  const unsigned literals = __popcll(cubes & 0x0f0f0f0f0f0f0f0full);
  return literals ? literals - 1 : 0;
}

// The tree of the cover of `truth` for leaves arriving at `arrival`.
template <bool Emit>
__device__ Tree sop_tree(const unsigned long long* table, unsigned truth, const std::uint32_t* arrival,
                         const NodeId* leaves, Emitter* emitter) {
  Tree tree;
  for (auto& d : tree.depth) d = kAbsent;
  if (truth == 0 || truth == kTruthOne) {
    tree.delay = 0;
    tree.output = truth ? kLitTrue : kLitFalse;
    return tree;
  }
  const auto cubes = table[truth];
  tree.area = cover_area(cubes);
  if (tree.area > kMaxLocal) return tree;
  Signal products[8];
  unsigned count = 0;
  for (; count < 8; ++count) {
    const auto cube = static_cast<unsigned>(cubes >> (8 * count)) & 0xffu;
    if (!cube) break;
    Signal literals[kMaxCutLeaves];
    unsigned n = 0;
    for (unsigned v = 0; v < kMaxCutLeaves; ++v) {
      if (!((cube >> v) & 1u)) continue;
      auto& s = literals[n++];
      s.time = arrival[v];
      for (auto& d : s.depth) d = kAbsent;
      s.depth[v] = 0;
      s.lit = 0;
      if constexpr (Emit) s.lit = (leaves[v] << 1) | (((cube >> (4 + v)) & 1u) ? 0u : 1u);
    }
    products[count] = join<Emit>(literals, n, false, emitter);
  }
  const auto sum = join<Emit>(products, count, true, emitter);
  tree.delay = sum.time;
  for (unsigned k = 0; k < kMaxCutLeaves; ++k) tree.depth[k] = sum.depth[k];
  tree.output = sum.lit;
  return tree;
}

// The faster polarity, then the smaller.
__device__ Tree evaluate(const unsigned long long* table, unsigned truth, const std::uint32_t* arrival) {
  auto positive = sop_tree<false>(table, truth, arrival, nullptr, nullptr);
  auto negative = sop_tree<false>(table, truth ^ 0xffffu, arrival, nullptr, nullptr);
  negative.negated = true;
  if (negative.delay < positive.delay ||
      (negative.delay == positive.delay && negative.area < positive.area))
    return negative;
  return positive;
}

// Arrival and ANDs of the cover of `truth`; delay kUnset when it needs more than kMaxLocal.
__device__ void sop_time(const unsigned long long* table, unsigned truth, const std::uint32_t* arrival,
                         std::uint32_t& delay, std::uint32_t& area) {
  delay = kUnset;
  area = 0;
  if (truth == 0 || truth == kTruthOne) {
    delay = 0;
    return;
  }
  const auto cubes = table[truth];
  area = cover_area(cubes);
  if (area > kMaxLocal) return;
  // Use one Kraft scale for both levels. No path exceeds 16 ANDs, so
  // raising an earlier literal to latest - 16 cannot change the root time.
  // Ignore unused variables even when their arrivals are later.
  static_assert(kMaxLocal <= 16);
  unsigned support = static_cast<unsigned>(cubes | (cubes >> 32));
  support |= support >> 16;
  support |= support >> 8;
  std::uint32_t latest = 0;
  for (unsigned v = 0; v < kMaxCutLeaves; ++v)
    if ((support >> v) & 1u) latest = max(latest, arrival[v]);
  std::uint32_t weights[kMaxCutLeaves];
  for (unsigned v = 0; v < kMaxCutLeaves; ++v)
    weights[v] = 1u << (16 - min(latest - arrival[v], 16u));

  // Round each product's weight up to a power of two, then do the
  // same for their sum. At most eight products each weigh at most 4 * 2^16.
  std::uint32_t sum = 0;
  for (auto rest = cubes; rest; rest >>= 8) {
    std::uint32_t product = 0;
    for (unsigned v = 0; v < kMaxCutLeaves; ++v)
      if ((rest >> v) & 1u) product += weights[v];
    sum += 1u << (32 - __clz(product - 1));
  }
  delay = latest + (32 - __clz(sum - 1) - 16);
}

// The same choice as evaluate(), without the tree.
__device__ Tree evaluate_time(const unsigned long long* table, unsigned truth,
                              const std::uint32_t* arrival) {
  Tree positive, negative;
  sop_time(table, truth, arrival, positive.delay, positive.area);
  sop_time(table, truth ^ 0xffffu, arrival, negative.delay, negative.area);
  negative.negated = true;
  if (negative.delay < positive.delay ||
      (negative.delay == positive.delay && negative.area < positive.area))
    return negative;
  return positive;
}

// ---- per-node state ---------------------------------------------------------------------

struct Counters {
  std::uint32_t tiles[4];
  std::uint32_t best_depth;
  std::uint32_t recovered_depth;
  std::uint32_t records[2];  // non-AND choices of the required and recovered covers
  unsigned long long cost[2];
  std::uint32_t emitted;
  std::uint32_t new_ands;
};
constexpr std::size_t kCounterWords = sizeof(Counters) / sizeof(std::uint32_t);
static_assert(sizeof(Counters) % sizeof(unsigned long long) == 0);
constexpr std::size_t kNodeArrays = 8;

// Choice word, written by its own node only: bits 0..3 the fastest candidate, 4..7 the
// choice of the required cover, 8..11 that of the recovered cover, 12..15 the stored cuts.
// Bits 16..31 hold the recovered area. Slot 0 is the plain AND, p > 0 is stored cut p - 1.
constexpr unsigned kStoredCuts = kMaxCutsPerNode - 1;
static_assert(kMaxCutsPerNode <= 16, "the choice word packs each slot in four bits");
static_assert(kMaxCutLeaves == 4, "the sum-of-products table covers 4-input functions");
constexpr unsigned kCutWords = kMaxCutLeaves + 1;
struct State {
  AigView g;
  const NodeId* order;  // the ANDs by level
  const std::uint32_t* fanout;
  std::uint32_t* cuts;  // kStoredCuts per node, kCutWords each: the leaves, then size << 16 | truth
  const unsigned long long* table;
  std::uint32_t* arrival;
  float* flow;
  std::uint32_t* required;    // required cover
  std::uint32_t* fastest;     // required times of the fastest cover; later the recovered cover's marks
  std::uint32_t* arrival2;    // recovered cover
  float* flow2;
  std::uint32_t* pending;
  std::uint32_t* choice;
  Counters* counters;
  // The area cover only.
  const std::uint32_t* library = nullptr;  // see build_library
  std::uint32_t* best = nullptr;           // kBestWords per node: the chosen cut and structure
  int* refs = nullptr;                     // uses in the current cover
  float* estimate = nullptr;               // expected uses, for the area flow
};

struct Leaves {
  unsigned size;
  unsigned truth;
  NodeId node[kMaxCutLeaves];
};

__device__ Leaves load_cut(const State& s, NodeId node, unsigned slot) {
  Leaves cut;
  const auto* word = s.cuts + (std::size_t{node} * kStoredCuts + slot - 1) * kCutWords;
  const auto meta = word[kMaxCutLeaves];
  cut.size = meta >> 16;
  cut.truth = meta & 0xffffu;
  for (unsigned i = 0; i < kMaxCutLeaves; ++i) cut.node[i] = i < cut.size ? word[i] : 0;
  return cut;
}

__device__ void store_cut(const State& s, NodeId node, unsigned slot, const Leaves& cut) {
  auto* word = s.cuts + (std::size_t{node} * kStoredCuts + slot - 1) * kCutWords;
  for (unsigned i = 0; i < kMaxCutLeaves; ++i) word[i] = cut.node[i];
  word[kMaxCutLeaves] = (cut.size << 16) | cut.truth;
}

struct Candidate {
  Tree tree;
  float flow = 0;
  Leaves cut;
  bool plain = false;  // the node's own AND; its depths are known
};

// Arrival, ANDs and area flow of a stored cut. Its leaves are all read: merge drops the
// others, and an irredundant cover names every variable the function depends on. The
// depths of the leaves in the tree come from with_depths, for the chosen candidate only.
__device__ Candidate evaluate_cut(const State& s, const Leaves& cut, const std::uint32_t* arrival,
                                  const float* flows) {
  Candidate c;
  c.cut = cut;
  std::uint32_t times[kMaxCutLeaves] = {};
  for (unsigned i = 0; i < cut.size; ++i) times[i] = arrival[cut.node[i]];
  c.tree = evaluate_time(s.table, cut.truth, times);
  for (auto& d : c.tree.depth) d = kAbsent;
  if (c.tree.delay == kUnset) return c;
  c.flow = static_cast<float>(c.tree.area);
  for (unsigned i = 0; i < cut.size; ++i) c.flow += flows[cut.node[i]];
  return c;
}

// Fills the depth of every leaf in the tree the commit builds. The tree reaches the same
// arrival as evaluate_time.
__device__ void with_depths(const State& s, Candidate& c, const std::uint32_t* arrival) {
  if (c.plain) return;
  std::uint32_t times[kMaxCutLeaves] = {};
  for (unsigned i = 0; i < c.cut.size; ++i) times[i] = arrival[c.cut.node[i]];
  const auto tree = evaluate(s.table, c.cut.truth, times);
  for (unsigned k = 0; k < kMaxCutLeaves; ++k) c.tree.depth[k] = tree.depth[k];
}

// Candidate `slot` of `node` for leaves arriving at `arrival`, with area flows `flows`.
__device__ Candidate candidate(const State& s, NodeId node, unsigned slot,
                               const std::uint32_t* arrival, const float* flows) {
  Candidate c;
  if (slot == 0) {
    c.plain = true;
    c.cut.size = 2;
    c.cut.truth = 0;
    c.cut.node[0] = s.g.fanin0[node] >> 1;
    c.cut.node[1] = s.g.fanin1[node] >> 1;
    c.tree.delay = 1 + max(arrival[c.cut.node[0]], arrival[c.cut.node[1]]);
    c.tree.area = 1;
    for (auto& d : c.tree.depth) d = kAbsent;
    c.tree.depth[0] = c.tree.depth[1] = 1;
    c.flow = 1 + flows[c.cut.node[0]] + flows[c.cut.node[1]];
    return c;
  }
  return evaluate_cut(s, load_cut(s, node, slot), arrival, flows);
}

__device__ unsigned slots(const State& s, NodeId node) { return 1 + ((s.choice[node] >> 12) & 15u); }

__device__ float per_use(const State& s, NodeId node, float flow) {
  return flow / static_cast<float>(max(1u, s.fanout[node]));
}

// The candidate of least flow whose arrival meets `limit`; ties go to the earlier one.
// Returns slot kMaxCutsPerNode when none does.
__device__ unsigned cheapest(const State& s, NodeId node, std::uint32_t limit,
                             const std::uint32_t* arrival, const float* flows, Candidate& out) {
  unsigned chosen = kMaxCutsPerNode;
  const auto count = slots(s, node);
  for (unsigned slot = 0; slot < count; ++slot) {
    const auto c = candidate(s, node, slot, arrival, flows);
    if (c.tree.delay == kUnset || c.tree.delay > limit) continue;
    if (chosen == kMaxCutsPerNode || c.flow < out.flow ||
        (c.flow == out.flow && c.tree.delay < out.tree.delay)) {
      chosen = slot;
      out = c;
    }
  }
  return chosen;
}

// The walks visit the ANDs in level order (backwards for the reverse walks), so a tile
// waits only for lower levels. In ID order a tile can mix levels far apart and hold its
// block while deep graphs leave the frontier narrow.
template <class Step>
struct ByLevel {
  Step step;
  const NodeId* order;
  NodeId first_and;
  __device__ bool operator()(NodeId position) const { return step(order[position - first_and]); }
};

// ---- forward walk: cuts and the fastest candidate of every node -------------------------
// The cuts of a node merge one cut of each fanin: the fanin itself, its plain AND, or one
// of its stored cuts. Leaves the function does not read are dropped, and so are dominated
// cuts (leaves containing another kept cut's). The node keeps the kStoredCuts whose
// balanced cover arrives first, then has the least area flow, then the fewest leaves (the
// priority cuts of a delay-oriented mapper). Its plain AND is not stored.

__device__ unsigned variable_mask(unsigned i) {
  switch (i) {
    case 0: return 0x5555;
    case 1: return 0x3333;
    case 2: return 0x0F0F;
    default: return 0x00FF;
  }
}

// The table of `truth` read with variable i at position pos[i] (or nowhere for -1).
__device__ unsigned remap(unsigned truth, const int (&pos)[kMaxCutLeaves], unsigned count) {
  unsigned out = 0;
#pragma unroll
  for (unsigned m = 0; m < 16; ++m) {
    unsigned index = 0;
#pragma unroll
    for (unsigned i = 0; i < kMaxCutLeaves; ++i)
      if (i < count && pos[i] >= 0) index |= ((m >> pos[i]) & 1u) << i;
    out |= ((truth >> index) & 1u) << m;
  }
  return out;
}

__device__ Leaves trivial_cut(NodeId node) {
  Leaves cut{};
  if (node == 0) return cut;  // the constant: no leaves, false
  cut.size = 1;
  cut.truth = 0xAAAA;
  cut.node[0] = node;
  return cut;
}

__device__ Leaves plain_cut(const State& s, NodeId node) {
  const Lit a = s.g.fanin0[node], b = s.g.fanin1[node];
  const Lit low = (a >> 1) < (b >> 1) ? a : b, high = (a >> 1) < (b >> 1) ? b : a;
  Leaves cut{};
  cut.size = 2;
  cut.node[0] = low >> 1;
  cut.node[1] = high >> 1;
  cut.truth = (0xAAAAu ^ (low & 1u ? 0xffffu : 0u)) & (0xCCCCu ^ (high & 1u ? 0xffffu : 0u));
  return cut;
}

// The cuts of a fanin a parent can merge.
__device__ unsigned fanin_cuts(const State& s, NodeId node, Leaves* out) {
  out[0] = trivial_cut(node);
  if (node < s.g.first_and) return 1;
  out[1] = plain_cut(s, node);
  const auto stored = (s.choice[node] >> 12) & 15u;
  for (unsigned k = 0; k < stored; ++k) out[2 + k] = load_cut(s, node, k + 1);
  return 2 + stored;
}

// The union of the leaves, if it has at most four.
__device__ bool merge_leaves(const Leaves& a, const Leaves& b, Leaves& out) {
  unsigned n = 0, i = 0, j = 0;
  while (i < a.size || j < b.size) {
    if (n == kMaxCutLeaves) return false;
    const NodeId x = i < a.size ? a.node[i] : ~0u, y = j < b.size ? b.node[j] : ~0u;
    const NodeId least = min(x, y);
    i += x == least;
    j += y == least;
    out.node[n++] = least;
  }
  for (unsigned k = n; k < kMaxCutLeaves; ++k) out.node[k] = 0;
  out.size = n;
  out.truth = 0;
  return true;
}

// The function of the AND over the union merge_leaves left in `out`, without the leaves it
// does not read.
__device__ void merge_truth(const Leaves& a, const Leaves& b, unsigned invert_a,
                            unsigned invert_b, Leaves& out) {
  const unsigned n = out.size;
  int pos_a[kMaxCutLeaves], pos_b[kMaxCutLeaves];
  for (unsigned k = 0, p = 0; k < a.size; ++k) {
    while (out.node[p] != a.node[k]) ++p;
    pos_a[k] = p;
  }
  for (unsigned k = 0, p = 0; k < b.size; ++k) {
    while (out.node[p] != b.node[k]) ++p;
    pos_b[k] = p;
  }
  const unsigned truth = ((remap(a.truth, pos_a, a.size) ^ invert_a) &
                          (remap(b.truth, pos_b, b.size) ^ invert_b)) & 0xffffu;
  // Drop the leaves the function does not read.
  int position[kMaxCutLeaves];
  unsigned kept = 0;
  for (unsigned k = 0; k < n; ++k) {
    const auto mask = variable_mask(k);
    const bool reads = ((truth >> (1u << k)) & mask) != (truth & mask);
    position[k] = reads ? static_cast<int>(kept) : -1;
    if (reads) out.node[kept++] = out.node[k];
  }
  // Variable k of the merged table is variable position[k] of the reduced one.
  out.truth = remap(truth, position, n);
  for (unsigned k = kept; k < kMaxCutLeaves; ++k) out.node[k] = 0;
  out.size = kept;
}

__device__ bool same_leaves(const Leaves& a, const Leaves& b) {
  if (a.size != b.size) return false;
  for (unsigned i = 0; i < a.size; ++i)
    if (a.node[i] != b.node[i]) return false;
  return true;
}

// Whether every leaf of `a` is a leaf of `b`, with `b` larger (both sorted).
__device__ bool dominates(const Leaves& a, const Leaves& b) {
  if (a.size >= b.size) return false;
  unsigned j = 0;
  for (unsigned i = 0; i < a.size; ++i) {
    while (j < b.size && b.node[j] < a.node[i]) ++j;
    if (j == b.size || b.node[j] != a.node[i]) return false;
  }
  return true;
}

struct Ranked {
  Leaves cut;
  std::uint32_t delay;
  float flow;
};

__device__ bool earlier(const Ranked& a, const Ranked& b) {
  if (a.delay != b.delay) return a.delay < b.delay;
  if (a.flow != b.flow) return a.flow < b.flow;
  return a.cut.size < b.cut.size;
}

struct Fastest {
  State s;
  __device__ bool operator()(NodeId node) const {
    const Lit l0 = s.g.fanin0[node], l1 = s.g.fanin1[node];
    const NodeId left = l0 >> 1, right = l1 >> 1;
    // A node is published after its fanins, and they after every node below them, so the
    // two fanins being known makes every cut leaf known.
    if (DeviceAtomic(s.arrival[left]).load(cuda::memory_order_acquire) == kUnset ||
        DeviceAtomic(s.arrival[right]).load(cuda::memory_order_acquire) == kUnset)
      return false;
    Leaves lefts[2 + kStoredCuts];
    const auto left_count = fanin_cuts(s, left, lefts);
    const auto plain = plain_cut(s, node);
    Ranked kept[kStoredCuts];
    unsigned count = 0;
    const auto right_count = right < s.g.first_and ? 1 : 2 + ((s.choice[right] >> 12) & 15u);
    for (unsigned j = 0; j < right_count; ++j) {
      const auto other = j == 0 ? trivial_cut(right) : j == 1 ? plain_cut(s, right)
                                                              : load_cut(s, right, j - 1);
      for (unsigned i = 0; i < left_count; ++i) {
        Leaves cut;
        if (!merge_leaves(lefts[i], other, cut)) continue;
        // A leaf set already kept (or the plain AND's) has this same function. The check
        // repeats after unread leaves are dropped.
        bool seen = same_leaves(cut, plain);
        for (unsigned k = 0; k < count && !seen; ++k) seen = same_leaves(kept[k].cut, cut);
        if (seen) continue;
        const auto size = cut.size;
        merge_truth(lefts[i], other, l0 & 1u ? 0xffffu : 0u, l1 & 1u ? 0xffffu : 0u, cut);
        if (cut.size != size) {
          seen = same_leaves(cut, plain);
          for (unsigned k = 0; k < count && !seen; ++k) seen = same_leaves(kept[k].cut, cut);
          if (seen) continue;
        }
        // A cut whose leaves contain a kept cut's is dominated and dropped, and a cut drops
        // the kept cuts it dominates: dominated cuts would fill the slots with leaf sets
        // from one part of the cone (6s163: 365 levels instead of 350).
        bool dominated = false;
        for (unsigned k = 0; k < count && !dominated; ++k) dominated = dominates(kept[k].cut, cut);
        if (dominated) continue;
        const auto c = evaluate_cut(s, cut, s.arrival, s.flow);
        if (c.tree.delay == kUnset) continue;
        const Ranked ranked{cut, c.tree.delay, c.flow};
        unsigned remaining = 0;
        for (unsigned k = 0; k < count; ++k)
          if (!dominates(cut, kept[k].cut)) kept[remaining++] = kept[k];
        count = remaining;
        unsigned at = count;
        if (count == kStoredCuts) {
          if (!earlier(ranked, kept[count - 1])) continue;
          at = count - 1;
        } else {
          ++count;
        }
        while (at > 0 && earlier(ranked, kept[at - 1])) {
          kept[at] = kept[at - 1];
          --at;
        }
        kept[at] = ranked;
      }
    }
    for (unsigned k = 0; k < count; ++k) store_cut(s, node, k + 1, kept[k].cut);
    const auto own = candidate(s, node, 0, s.arrival, s.flow);
    std::uint32_t delay = own.tree.delay;
    unsigned best_slot = 0;
    float least = own.flow, best_flow = own.flow;
    for (unsigned k = 0; k < count; ++k) {
      least = min(least, kept[k].flow);
      if (kept[k].delay < delay || (kept[k].delay == delay && kept[k].flow < best_flow)) {
        delay = kept[k].delay;
        best_flow = kept[k].flow;
        best_slot = k + 1;
      }
    }
    s.flow[node] = per_use(s, node, least);
    s.choice[node] = best_slot | (count << 12);
    DeviceAtomic(s.arrival[node]).store(delay, cuda::memory_order_release);
    return true;
  }
};

__global__ void fastest_walk(State s) {
  detail::warp_traverse<false>(s.g.node_count, s.g.first_and, &s.counters->tiles[0],
                               ByLevel<Fastest>{Fastest{s}, s.order, s.g.first_and});
}

// ---- reverse walk: the required cover, and the required times of the fastest cover ------

__device__ void require(std::uint32_t* times, const State& s, NodeId node, std::uint32_t time) {
  if (node >= s.g.first_and) atomicMin(times + node, time);
}

__device__ void release_fanins(const State& s, NodeId node) {
  const NodeId fanins[2] = {s.g.fanin0[node] >> 1, s.g.fanin1[node] >> 1};
  for (const NodeId id : fanins) {
    if (id >= s.g.first_and) DeviceAtomic(s.pending[id]).fetch_sub(1u, cuda::memory_order_acq_rel);
  }
}

struct Required {
  State s;
  unsigned long long* cost;
  std::uint32_t* records;
  __device__ bool operator()(NodeId node) const {
    if (DeviceAtomic(s.pending[node]).load(cuda::memory_order_acquire)) return false;
    const auto limit = DeviceAtomic(s.required[node]).load(cuda::memory_order_relaxed);
    unsigned chosen = 0;
    if (limit != kFree) {
      const NodeId left = s.g.fanin0[node] >> 1, right = s.g.fanin1[node] >> 1;
      if (1 + max(s.arrival[left], s.arrival[right]) <= limit) {
        require(s.required, s, left, limit - 1);
        require(s.required, s, right, limit - 1);
        *cost += 1;
      } else {
        Candidate c;
        chosen = cheapest(s, node, limit, s.arrival, s.flow, c);
        // The fastest candidate meets every required time this walk assigns.
        if (chosen == kMaxCutsPerNode) {
          chosen = s.choice[node] & 15u;
          c = candidate(s, node, chosen, s.arrival, s.flow);
        }
        with_depths(s, c, s.arrival);
        for (unsigned i = 0; i < c.cut.size; ++i)
          if (c.tree.depth[i] != kAbsent) require(s.required, s, c.cut.node[i], limit - c.tree.depth[i]);
        *cost += c.tree.area;
        *records += chosen != 0;
      }
    }
    const auto fast_limit = DeviceAtomic(s.fastest[node]).load(cuda::memory_order_relaxed);
    if (fast_limit != kFree) {
      auto c = candidate(s, node, s.choice[node] & 15u, s.arrival, s.flow);
      with_depths(s, c, s.arrival);
      for (unsigned i = 0; i < c.cut.size; ++i)
        if (c.tree.depth[i] != kAbsent)
          require(s.fastest, s, c.cut.node[i], fast_limit - c.tree.depth[i]);
    }
    s.choice[node] |= chosen << 4;
    release_fanins(s, node);
    return true;
  }
};

__global__ void required_walk(State s) {
  unsigned long long cost = 0;
  std::uint32_t records = 0;
  detail::warp_traverse<true>(s.g.node_count, s.g.first_and, &s.counters->tiles[1],
                              ByLevel<Required>{Required{s, &cost, &records}, s.order, s.g.first_and});
  if (cost) atomicAdd(&s.counters->cost[0], cost);
  if (records) atomicAdd(&s.counters->records[0], records);
}

// ---- forward walk: area recovery under the required times of the fastest cover --------

struct Recover {
  State s;
  __device__ bool operator()(NodeId node) const {
    const NodeId left = s.g.fanin0[node] >> 1, right = s.g.fanin1[node] >> 1;
    if (DeviceAtomic(s.arrival2[left]).load(cuda::memory_order_acquire) == kUnset ||
        DeviceAtomic(s.arrival2[right]).load(cuda::memory_order_acquire) == kUnset)
      return false;
    const auto limit = s.fastest[node];
    auto chosen = candidate(s, node, 0, s.arrival2, s.flow2);
    unsigned slot = 0;
    if (limit != kFree && chosen.tree.delay > limit) {
      Candidate c;
      slot = cheapest(s, node, limit, s.arrival2, s.flow2, c);
      if (slot == kMaxCutsPerNode) {
        // Nothing meets the time; the depth check of this cover rejects it.
        slot = 0;
        const auto count = slots(s, node);
        for (unsigned k = 1; k < count; ++k) {
          const auto other = candidate(s, node, k, s.arrival2, s.flow2);
          if (other.tree.delay == kUnset) continue;
          if (other.tree.delay < chosen.tree.delay ||
              (other.tree.delay == chosen.tree.delay && other.flow < chosen.flow)) {
            chosen = other;
            slot = k;
          }
        }
      } else {
        chosen = c;
      }
    }
    s.flow2[node] = per_use(s, node, chosen.flow);
    // Save the area so the last walk skips timing both polarities again.
    s.choice[node] |= (slot << 8) | (chosen.tree.area << 16);
    DeviceAtomic(s.arrival2[node]).store(chosen.tree.delay, cuda::memory_order_release);
    return true;
  }
};

__global__ void recover_walk(State s) {
  detail::warp_traverse<false>(s.g.node_count, s.g.first_and, &s.counters->tiles[2],
                               ByLevel<Recover>{Recover{s}, s.order, s.g.first_and});
}

// ---- reverse walk: the nodes of the recovered cover -------------------------------------

struct Recovered {
  State s;
  unsigned long long* cost;
  std::uint32_t* records;
  __device__ bool operator()(NodeId node) const {
    if (DeviceAtomic(s.pending[node]).load(cuda::memory_order_acquire)) return false;
    auto* used = s.fastest;
    if (DeviceAtomic(used[node]).load(cuda::memory_order_relaxed)) {
      const auto slot = (s.choice[node] >> 8) & 15u;
      // Every leaf is read. The recovery walk already chose the polarity.
      const auto cut = slot ? load_cut(s, node, slot) : plain_cut(s, node);
      for (unsigned i = 0; i < cut.size; ++i) {
        const auto leaf = cut.node[i];
        if (leaf >= s.g.first_and)
          DeviceAtomic(used[leaf]).store(1u, cuda::memory_order_relaxed);
      }
      *cost += s.choice[node] >> 16;
      *records += slot != 0;
    }
    release_fanins(s, node);
    return true;
  }
};

__global__ void recovered_walk(State s) {
  unsigned long long cost = 0;
  std::uint32_t records = 0;
  detail::warp_traverse<true>(s.g.node_count, s.g.first_and, &s.counters->tiles[3],
                              ByLevel<Recovered>{Recovered{s, &cost, &records}, s.order,
                                                 s.g.first_and});
  if (cost) atomicAdd(&s.counters->cost[1], cost);
  if (records) atomicAdd(&s.counters->records[1], records);
}

// ---- area cover -------------------------------------------------------------------------
// `restructure --area` maps the graph to a cover of 4-input cuts with the fewest cuts under the depth bound
// and rebuilds every cut of the cover from the structure of its function with the fewest ANDs
// that meets the cut's required time: the node's own AND, a balanced sum of products (as
// above), or one of the structures of the 4-input NPN library that no other beats in ANDs and
// in every leaf's depth (kLibraryImpls at most).
//
//   delay walk -> cover -> area-flow walk -> cover -> area-flow walk -> cover
//              -> exact-area walk -> cover -> exact-area walk -> cover -> commit
//
// A cut costs one, whatever its ANDs. Counted in ANDs, the cover keeps the existing structure
// almost everywhere and removes a few dozen ANDs from a resyn2rs result; the fewest cuts
// restructure most of the graph, and a resyn2rs after it reaches fewer ANDs than it does from
// the unchanged graph.
//
// Every walk keeps the node's previous choice as a candidate, so a node of the cover still
// meets the required time the last cover gave it, and the outputs stay within the bound.
// The exact-area walks evaluate a candidate on private use counts (see Local) and update the
// shared counts only for the choice, so the result can vary between runs.

constexpr unsigned kLibraryImpls = 4;
constexpr unsigned kSopPositive = kLibraryImpls, kSopNegative = kLibraryImpls + 1;
constexpr unsigned kPlainImpl = 15;
constexpr unsigned kBestWords = kCutWords + 1;  // the cut, then its structure (impl)
constexpr std::size_t kLibraryShapes = std::size_t{1} << 16;           // word per (truth, impl)
constexpr std::size_t kLibraryPrograms = kLibraryShapes * kLibraryImpls;  // subgraph | perm | phase
constexpr std::size_t kLibraryPerms = 2 * kLibraryPrograms;
constexpr std::size_t kLibraryEdges = kLibraryPerms + rwr::kNumPerms;  // where the edges start
constexpr std::size_t kLibraryGraphs = kLibraryEdges + 1;
constexpr std::uint32_t kShapeValid = 1u << 5;
constexpr unsigned kNoDepth = 15;

// The library structures of every truth table: ANDs and leaf depths (kLibraryShapes words per
// implementation slot), how to instantiate them, the permutations, the subgraphs and their
// edges. The structures kept for a class are those no other one beats in ANDs and in every
// input's depth, fewest ANDs first and always the shallowest; a truth table takes its class's
// structures with the inputs permuted.
std::vector<std::uint32_t> build_library() {
  struct Shape {
    std::uint32_t id;    // global subgraph index
    std::uint32_t area;  // ANDs
    std::array<std::uint8_t, 4> depth;  // per canonical input; kNoDepth when not read
  };
  const auto deepest = [](const Shape& a) {
    int d = 0;
    for (auto x : a.depth) d = x == kNoDepth ? d : std::max(d, int{x});
    return d;
  };
  const auto no_worse = [](const Shape& a, const Shape& b) {
    if (a.area > b.area) return false;
    for (int i = 0; i < 4; ++i) {
      const int da = a.depth[i] == kNoDepth ? -1 : a.depth[i];
      const int db = b.depth[i] == kNoDepth ? -1 : b.depth[i];
      if (da > db) return false;
    }
    return true;
  };
  std::vector<std::uint32_t> graphs, edges;
  std::vector<std::vector<Shape>> kept(rwr::kNumClasses);
  std::vector<const rwr::Subgraph*> subgraph;
  for (std::uint32_t cls = 0; cls < rwr::kNumClasses; ++cls) {
    std::vector<Shape> shapes;
    for (const auto& g : rwr::class_subgraphs(static_cast<std::uint8_t>(cls))) {
      const auto id = static_cast<std::uint32_t>(graphs.size());
      graphs.push_back(static_cast<std::uint32_t>(edges.size()) |
                       (static_cast<std::uint32_t>(g.nodes.size()) << 16) |
                       (std::uint32_t{g.root} << 24));
      subgraph.push_back(&g);
      std::vector<std::array<int, 4>> depth(rwr::kSubgraphFirstNode + g.nodes.size());
      for (auto& d : depth) d.fill(-1);
      for (int i = 0; i < 4; ++i) depth[rwr::kSubgraphFirstInput + i][i] = 0;
      for (std::size_t k = 0; k < g.nodes.size(); ++k) {
        const auto& node = g.nodes[k];
        edges.push_back(node.lit0 | (node.lit1 << 8));
        for (int i = 0; i < 4; ++i) {
          const int deeper = std::max(depth[node.lit0 >> 1][i], depth[node.lit1 >> 1][i]);
          depth[rwr::kSubgraphFirstNode + k][i] = deeper < 0 ? -1 : deeper + 1;
        }
      }
      if (g.nodes.size() > kMaxLocal) continue;
      Shape shape{id, static_cast<std::uint32_t>(g.nodes.size()), {}};
      bool packs = true;  // every depth fits the four bits it is stored in, below kNoDepth
      for (int i = 0; i < 4; ++i) {
        const int d = depth[g.root >> 1][i];
        packs &= d < static_cast<int>(kNoDepth);
        shape.depth[i] = d < 0 ? kNoDepth : static_cast<std::uint8_t>(d);
      }
      if (packs) shapes.push_back(shape);
    }
    auto& out = kept[cls];
    for (std::size_t i = 0; i < shapes.size(); ++i) {
      bool beaten = false;
      for (std::size_t j = 0; j < shapes.size() && !beaten; ++j)
        beaten = j != i && no_worse(shapes[j], shapes[i]) && (!no_worse(shapes[i], shapes[j]) || j < i);
      if (!beaten) out.push_back(shapes[i]);
    }
    std::stable_sort(out.begin(), out.end(), [&](const Shape& a, const Shape& b) {
      return a.area != b.area ? a.area < b.area : deepest(a) < deepest(b);
    });
    if (out.size() > kLibraryImpls) {
      const auto shallow = *std::min_element(out.begin(), out.end(), [&](const Shape& a, const Shape& b) {
        return deepest(a) != deepest(b) ? deepest(a) < deepest(b) : a.area < b.area;
      });
      out.resize(kLibraryImpls);
      if (std::none_of(out.begin(), out.end(), [&](const Shape& x) { return x.id == shallow.id; }))
        out.back() = shallow;
    }
  }
  if (edges.size() > 0xffffu || graphs.size() > 0xffffu) return {};
  std::vector<std::uint32_t> library(kLibraryGraphs + graphs.size() + edges.size(), 0);
  for (std::uint8_t i = 0; i < rwr::kNumPerms; ++i) {
    const auto& p = rwr::permutation(i);
    library[kLibraryPerms + i] = p[0] | (p[1] << 2) | (p[2] << 4) | (p[3] << 6);
  }
  library[kLibraryEdges] = static_cast<std::uint32_t>(kLibraryGraphs + graphs.size());
  std::copy(graphs.begin(), graphs.end(), library.begin() + kLibraryGraphs);
  std::copy(edges.begin(), edges.end(), library.begin() + kLibraryGraphs + graphs.size());

  for (std::uint32_t t = 0; t < kLibraryShapes; ++t) {
    const auto info = rwr::npn_lookup(static_cast<std::uint16_t>(t));
    const auto cls = info.cls ? info.cls : rwr::npn_lookup(static_cast<std::uint16_t>(t ^ 0xffffu)).cls;
    const auto& perm = rwr::permutation(info.perm);
    unsigned slot = 0;
    for (const auto& shape : kept[cls]) {
      const auto& g = *subgraph[shape.id];
      // Check the instance on truth tables. ABC leaves the output phase of the complemented
      // representatives unset, so the other output phase is tried too.
      std::uint32_t phase = info.phase;
      bool found = false;
      for (int attempt = 0; attempt < 2 && !found; ++attempt) {
        if (attempt) phase ^= 16u;
        std::uint16_t value[rwr::kSubgraphFirstNode + rwr::kMaxSubgraphNodes] = {};
        for (int i = 0; i < 4; ++i)
          value[rwr::kSubgraphFirstInput + i] =
              rwr::kVarTruth[perm[i]] ^ (((phase >> i) & 1u) ? 0xffffu : 0u);
        const auto lit = [&](std::uint8_t l) {
          return static_cast<std::uint16_t>(value[l >> 1] ^ ((l & 1u) ? 0xffffu : 0u));
        };
        for (std::size_t k = 0; k < g.nodes.size(); ++k)
          value[rwr::kSubgraphFirstNode + k] = lit(g.nodes[k].lit0) & lit(g.nodes[k].lit1);
        found = static_cast<std::uint16_t>(lit(g.root) ^ (((phase >> 4) & 1u) ? 0xffffu : 0u)) == t;
      }
      if (!found) continue;
      std::uint32_t word = shape.area | kShapeValid;
      for (int i = 0; i < 4; ++i) word |= std::uint32_t{shape.depth[i]} << (8 + 4 * perm[i]);
      library[slot * kLibraryShapes + t] = word;
      library[kLibraryPrograms + slot * kLibraryShapes + t] =
          shape.id | (std::uint32_t{info.perm} << 16) | (phase << 24);
      ++slot;
    }
  }
  return library;
}

struct Choice {
  std::uint32_t delay = kUnset;
  std::uint32_t area = 0;
  unsigned impl = kPlainImpl;
};

// The cheapest structure of `truth` arriving by `limit` (fewest ANDs, then earliest); the
// earliest one when none does.
__device__ Choice choose(const State& s, unsigned truth, const std::uint32_t* times, unsigned size,
                         std::uint32_t limit) {
  Choice best;
  bool feasible = false;
  const auto consider = [&](std::uint32_t delay, std::uint32_t area, unsigned impl) {
    if (delay == kUnset) return;
    const bool ok = delay <= limit;
    bool better;
    if (best.delay == kUnset || ok != feasible) better = best.delay == kUnset || ok;
    else if (ok) better = area < best.area || (area == best.area && delay < best.delay);
    else better = delay < best.delay || (delay == best.delay && area < best.area);
    if (!better) return;
    best = {delay, area, impl};
    feasible = ok;
  };
  for (unsigned k = 0; k < kLibraryImpls; ++k) {
    const auto word = s.library[k * kLibraryShapes + truth];
    if (!(word & kShapeValid)) break;
    std::uint32_t delay = 0;
    for (unsigned v = 0; v < size; ++v) {
      const auto depth = (word >> (8 + 4 * v)) & 15u;
      if (depth != kNoDepth) delay = max(delay, times[v] + depth);
    }
    consider(delay, word & 31u, k);
  }
  std::uint32_t delay, area;
  sop_time(s.table, truth, times, delay, area);
  consider(delay, area, kSopPositive);
  sop_time(s.table, truth ^ 0xffffu, times, delay, area);
  consider(delay, area, kSopNegative);
  return best;
}

struct Option {
  Leaves cut;
  Choice choice;
  float flow = 0;
};

__device__ void leaf_times(const State& s, const Leaves& cut, std::uint32_t* times) {
  for (unsigned i = 0; i < kMaxCutLeaves; ++i) times[i] = i < cut.size ? s.arrival[cut.node[i]] : 0u;
}

__device__ Option cut_option(const State& s, const Leaves& cut, std::uint32_t limit) {
  Option o;
  o.cut = cut;
  std::uint32_t times[kMaxCutLeaves];
  leaf_times(s, cut, times);
  o.choice = choose(s, cut.truth, times, cut.size, limit);
  if (o.choice.delay == kUnset) return o;
  o.flow = 1.f;
  for (unsigned i = 0; i < cut.size; ++i) o.flow += s.flow[cut.node[i]];
  return o;
}

__device__ Option plain_option(const State& s, NodeId node) {
  Option o;
  o.cut = plain_cut(s, node);
  o.choice = {1 + max(s.arrival[o.cut.node[0]], s.arrival[o.cut.node[1]]), 1, kPlainImpl};
  o.flow = 1 + s.flow[o.cut.node[0]] + s.flow[o.cut.node[1]];
  return o;
}

__device__ Leaves load_best(const State& s, NodeId node, std::uint32_t& impl_word) {
  const auto* word = s.best + std::size_t{node} * kBestWords;
  Leaves cut;
  const auto meta = word[kMaxCutLeaves];
  cut.size = meta >> 16;
  cut.truth = meta & 0xffffu;
  for (unsigned i = 0; i < kMaxCutLeaves; ++i) cut.node[i] = i < cut.size ? word[i] : 0;
  impl_word = word[kCutWords];
  return cut;
}

__device__ void store_best(const State& s, NodeId node, const Option& o) {
  auto* word = s.best + std::size_t{node} * kBestWords;
  for (unsigned i = 0; i < kMaxCutLeaves; ++i) word[i] = o.cut.node[i];
  word[kMaxCutLeaves] = (o.cut.size << 16) | o.cut.truth;
  word[kCutWords] = o.choice.impl;
}

// The depth of every leaf in structure `impl` of the cut.
__device__ void impl_depths(const State& s, const Leaves& cut, unsigned impl, const std::uint32_t* times,
                            std::uint8_t* depth) {
  for (unsigned i = 0; i < kMaxCutLeaves; ++i) depth[i] = kAbsent;
  if (impl == kPlainImpl) {
    depth[0] = depth[1] = 1;
  } else if (impl < kLibraryImpls) {
    const auto word = s.library[impl * kLibraryShapes + cut.truth];
    for (unsigned v = 0; v < cut.size; ++v) {
      const auto d = (word >> (8 + 4 * v)) & 15u;
      depth[v] = d == kNoDepth ? kAbsent : static_cast<std::uint8_t>(d);
    }
  } else {
    const auto tree = sop_tree<false>(s.table, cut.truth ^ (impl == kSopNegative ? 0xffffu : 0u),
                                      times, nullptr, nullptr);
    for (unsigned i = 0; i < kMaxCutLeaves; ++i) depth[i] = tree.depth[i];
  }
}

// The use count of `node`, read atomically: other threads of an exact-area walk update it.
__device__ int load_uses(const State& s, NodeId node) {
  return static_cast<int>(
      DeviceAtomic(reinterpret_cast<std::uint32_t&>(s.refs[node])).load(cuda::memory_order_relaxed));
}

// Every structure of a cut reads all of its leaves: merge_truth drops the leaves the function
// does not depend on, the plain cut's two fanins differ, and an irredundant sum of products or
// a library structure of a function reads every variable it depends on. So the walks below
// follow all leaves of a cut, and AreaCover, which references only the leaves its structure's
// depths name, references the same set.
//
// Adds `delta` to the uses of the leaves of `cut` and follows the chosen cuts of nodes whose
// use count crosses zero. The walk stops after kAreaVisits nodes: the cover walk recounts the
// uses after every pass, so a truncated walk only misjudges later costs in this pass.
constexpr unsigned kAreaVisits = 64;
__device__ void ref_area(const State& s, const Leaves& cut, int delta) {
  NodeId stack[kAreaVisits + kMaxCutLeaves];
  unsigned top = 0, visits = 0;
  for (unsigned i = 0; i < cut.size; ++i)
    if (cut.node[i] >= s.g.first_and) stack[top++] = cut.node[i];
  while (top) {
    const NodeId node = stack[--top];
    const int before = atomicAdd(s.refs + node, delta);
    if (delta > 0 ? before != 0 : before != 1) continue;
    if (++visits == kAreaVisits) break;
    std::uint32_t word;
    const auto leaves = load_best(s, node, word);
    for (unsigned i = 0; i < leaves.size && top < kAreaVisits; ++i)
      if (leaves.node[i] >= s.g.first_and) stack[top++] = leaves.node[i];
  }
}

// The exact area of a candidate, simulated with private use counts so that nodes evaluated at
// the same time do not see each other's trial dereferences. `Local` holds the changes to the
// shared counts this node's simulation made.
struct Local {
  NodeId node[kAreaVisits];
  int delta[kAreaVisits];
  unsigned size = 0;
  __device__ int* find(NodeId id, bool add) {
    for (unsigned i = 0; i < size; ++i)
      if (node[i] == id) return delta + i;
    if (!add || size == kAreaVisits) return nullptr;
    node[size] = id;
    delta[size] = 0;
    return delta + size++;
  }
};

// Moves the uses of the leaves of `cut` by `step` in `local` and follows the nodes whose
// count crosses zero. Returns the ANDs that become used or unused.
__device__ std::uint32_t simulate(const State& s, Local& local, const Leaves& cut, int step) {
  NodeId stack[kAreaVisits + kMaxCutLeaves];
  unsigned top = 0;
  std::uint32_t area = 0;
  for (unsigned i = 0; i < cut.size; ++i)
    if (cut.node[i] >= s.g.first_and) stack[top++] = cut.node[i];
  while (top) {
    const NodeId node = stack[--top];
    int* delta = local.find(node, true);
    if (!delta) return area;  // out of room: the rest is not counted
    const int before = load_uses(s, node) + *delta;
    *delta += step;
    if (step > 0 ? before > 0 : before != 1) continue;
    std::uint32_t word;
    const auto leaves = load_best(s, node, word);
    ++area;
    for (unsigned i = 0; i < leaves.size && top < kAreaVisits; ++i)
      if (leaves.node[i] >= s.g.first_and) stack[top++] = leaves.node[i];
  }
  return area;
}

enum class AreaMode : unsigned { delay, flow, exact };

__device__ bool ranks_before(const Ranked& a, const Ranked& b, bool by_delay) {
  if (by_delay) return earlier(a, b);
  if (a.flow != b.flow) return a.flow < b.flow;
  if (a.delay != b.delay) return a.delay < b.delay;
  return a.cut.size < b.cut.size;
}

struct AreaForward {
  State s;
  AreaMode mode;
  __device__ bool operator()(NodeId node) const {
    const Lit l0 = s.g.fanin0[node], l1 = s.g.fanin1[node];
    const NodeId left = l0 >> 1, right = l1 >> 1;
    if (DeviceAtomic(s.arrival[left]).load(cuda::memory_order_acquire) == kUnset ||
        DeviceAtomic(s.arrival[right]).load(cuda::memory_order_acquire) == kUnset)
      return false;
    const auto limit = s.required[node];
    const bool by_delay = mode == AreaMode::delay;
    Leaves lefts[2 + kStoredCuts];
    const auto left_count = fanin_cuts(s, left, lefts);
    const auto plain = plain_cut(s, node);
    Ranked kept[kStoredCuts];
    unsigned count = 0;
    const auto right_count = right < s.g.first_and ? 1 : 2 + ((s.choice[right] >> 12) & 15u);
    for (unsigned j = 0; j < right_count; ++j) {
      const auto other = j == 0 ? trivial_cut(right) : j == 1 ? plain_cut(s, right)
                                                              : load_cut(s, right, j - 1);
      for (unsigned i = 0; i < left_count; ++i) {
        Leaves cut;
        if (!merge_leaves(lefts[i], other, cut)) continue;
        bool seen = same_leaves(cut, plain);
        for (unsigned k = 0; k < count && !seen; ++k) seen = same_leaves(kept[k].cut, cut);
        if (seen) continue;
        const auto size = cut.size;
        merge_truth(lefts[i], other, l0 & 1u ? 0xffffu : 0u, l1 & 1u ? 0xffffu : 0u, cut);
        if (cut.size != size) {
          seen = same_leaves(cut, plain);
          for (unsigned k = 0; k < count && !seen; ++k) seen = same_leaves(kept[k].cut, cut);
          if (seen) continue;
        }
        bool dominated = false;
        for (unsigned k = 0; k < count && !dominated; ++k) dominated = dominates(kept[k].cut, cut);
        if (dominated) continue;
        const auto o = cut_option(s, cut, limit);
        if (o.choice.delay == kUnset || (limit != kFree && o.choice.delay > limit)) continue;
        const Ranked ranked{cut, o.choice.delay, o.flow};
        unsigned remaining = 0;
        for (unsigned k = 0; k < count; ++k)
          if (!dominates(cut, kept[k].cut)) kept[remaining++] = kept[k];
        count = remaining;
        unsigned at = count;
        if (count == kStoredCuts) {
          if (!ranks_before(ranked, kept[count - 1], by_delay)) continue;
          at = count - 1;
        } else {
          ++count;
        }
        while (at > 0 && ranks_before(ranked, kept[at - 1], by_delay)) {
          kept[at] = kept[at - 1];
          --at;
        }
        kept[at] = ranked;
      }
    }
    for (unsigned k = 0; k < count; ++k) store_cut(s, node, k + 1, kept[k].cut);
    s.choice[node] = count << 12;

    // The candidates: the plain AND, the stored cuts and the previous choice.
    const bool exact = mode == AreaMode::exact;
    const int uses = exact ? load_uses(s, node) : 0;
    std::uint32_t old_word = 0;
    Leaves old_cut{};
    const bool has_old = mode != AreaMode::delay;
    if (has_old) old_cut = load_best(s, node, old_word);
    Local freed;
    if (exact && uses > 0) simulate(s, freed, old_cut, -1);
    Option best;
    float best_cost = 0;
    bool best_ok = false;
    const auto consider = [&](const Option& o) {
      if (o.choice.delay == kUnset) return;
      const bool ok = limit == kFree || o.choice.delay <= limit;
      float cost;
      if (by_delay) cost = static_cast<float>(o.choice.delay);
      else if (exact && ok) {
        Local trial = freed;
        cost = static_cast<float>(1 + simulate(s, trial, o.cut, 1));
      } else cost = o.flow;
      bool better;
      if (best.choice.delay == kUnset || ok != best_ok) better = best.choice.delay == kUnset || ok;
      else if (!ok) better = o.choice.delay < best.choice.delay;
      else better = cost < best_cost || (cost == best_cost && (by_delay ? o.flow < best.flow
                                                                         : o.choice.delay < best.choice.delay));
      if (!better) return;
      best = o;
      best_cost = cost;
      best_ok = ok;
    };
    consider(plain_option(s, node));
    for (unsigned k = 0; k < count; ++k) consider(cut_option(s, kept[k].cut, limit));
    if (has_old && (old_word & 15u) != kPlainImpl) consider(cut_option(s, old_cut, limit));
    // Reference the new structure before releasing the old one, so that the leaves they share
    // never look unused to the nodes evaluated at the same time.
    if (exact && uses > 0 && !same_leaves(best.cut, old_cut)) {
      ref_area(s, best.cut, 1);
      ref_area(s, old_cut, -1);
    }
    store_best(s, node, best);
    s.flow[node] = best.flow / max(1.f, s.estimate[node]);
    DeviceAtomic(s.arrival[node]).store(best.choice.delay, cuda::memory_order_release);
    return true;
  }
};

struct AreaCounters {
  std::uint32_t tiles;    // the tile counter of the running walk
  std::uint32_t late;     // cover nodes whose structure misses the required time
  std::uint32_t records;  // cover nodes that do not keep their AND
  std::uint32_t emitted;
  unsigned long long luts;
  std::uint32_t new_ands;
  std::uint32_t depth;
};

__global__ void area_forward(State s, AreaMode mode, AreaCounters* counters) {
  detail::tile_traverse<false>(s.g.node_count, s.g.first_and, &counters->tiles,
                               ByLevel<AreaForward>{AreaForward{s, mode}, s.order, s.g.first_and});
}

// From the outputs down: the nodes of the cover, their uses and required times, and the cuts
// of the cover. The expected uses blend in this cover's.
struct AreaCover {
  State s;
  AreaCounters* counters;
  unsigned long long* luts;
  std::uint32_t* records;
  __device__ bool operator()(NodeId node) const {
    if (DeviceAtomic(s.pending[node]).load(cuda::memory_order_acquire)) return false;
    const int uses = load_uses(s, node);
    if (uses > 0) {
      const auto limit = DeviceAtomic(s.required[node]).load(cuda::memory_order_relaxed);
      std::uint32_t word;
      const auto cut = load_best(s, node, word);
      std::uint32_t times[kMaxCutLeaves];
      leaf_times(s, cut, times);
      std::uint8_t depth[kMaxCutLeaves];
      const auto impl = word & 15u;
      impl_depths(s, cut, impl, times, depth);
      if (s.arrival[node] > limit) atomicAdd(&counters->late, 1u);
      for (unsigned i = 0; i < cut.size; ++i) {
        const auto leaf = cut.node[i];
        if (depth[i] == kAbsent || leaf < s.g.first_and) continue;
        atomicAdd(s.refs + leaf, 1);
        atomicMin(s.required + leaf, limit >= depth[i] ? limit - depth[i] : 0u);
      }
      ++*luts;
      *records += impl != kPlainImpl;
    }
    s.estimate[node] = (2.f * s.estimate[node] + static_cast<float>(max(uses, 0))) / 3.f;
    release_fanins(s, node);
    return true;
  }
};

__global__ void area_cover(State s, AreaCounters* counters) {
  unsigned long long luts = 0;
  std::uint32_t records = 0;
  detail::tile_traverse<true>(s.g.node_count, s.g.first_and, &counters->tiles,
                              ByLevel<AreaCover>{AreaCover{s, counters, &luts, &records}, s.order,
                                                 s.g.first_and});
  if (luts) atomicAdd(&counters->luts, luts);
  if (records) atomicAdd(&counters->records, records);
}

__global__ void area_initialize(State s) {
  const NodeId node = thread_index();
  if (node >= s.g.node_count) return;
  const bool input = node < s.g.first_and;
  s.arrival[node] = input ? 0u : kUnset;
  s.flow[node] = 0.f;
  s.required[node] = kFree;
  s.choice[node] = 0;
  s.refs[node] = 0;
  s.estimate[node] = static_cast<float>(s.fanout[node]);
}

// Before a forward walk: arrivals unknown above the inputs.
__global__ void area_unset(State s) {
  const NodeId node = s.g.first_and + thread_index();
  if (node < s.g.node_count) s.arrival[node] = kUnset;
}

// Before a cover walk: no uses, no required times, then the outputs at the bound.
__global__ void area_clear(State s) {
  const NodeId node = thread_index();
  if (node >= s.g.node_count) return;
  s.refs[node] = 0;
  s.required[node] = kFree;
  s.pending[node] = 0;
}

__global__ void area_outputs(State s, std::uint32_t bound, AreaCounters* counters) {
  const auto i = thread_index();
  if (i >= s.g.po_count) return;
  const NodeId node = s.g.pos[i] >> 1;
  atomicMax(&counters->depth, s.arrival[node]);
  if (node < s.g.first_and) return;
  atomicAdd(s.refs + node, 1);
  atomicMin(s.required + node, bound);
}

// One replacement per node of the cover that does not keep its AND.
__global__ void area_emit(State s, ReplacementRecord* records, std::uint32_t* winner_by_root,
                          AreaCounters* counters) {
  const NodeId node = s.g.first_and + thread_index();
  if (node >= s.g.node_count || s.refs[node] <= 0) return;
  std::uint32_t word;
  const auto cut = load_best(s, node, word);
  const auto impl = word & 15u;
  if (impl == kPlainImpl) return;
  std::uint32_t times[kMaxCutLeaves];
  leaf_times(s, cut, times);
  const auto index = atomicAdd(&counters->emitted, 1u);
  auto& record = records[index];
  Emitter emitter{record.ands, s.g.node_count, 0};
  Lit output;
  if (impl < kLibraryImpls) {
    const auto program = s.library[kLibraryPrograms + impl * kLibraryShapes + cut.truth];
    const auto perm = s.library[kLibraryPerms + ((program >> 16) & 0xffu)];
    const auto phase = program >> 24;
    const auto rec = s.library[kLibraryGraphs + (program & 0xffffu)];
    Lit map[rwr::kSubgraphFirstNode + kMaxLocal];
    map[0] = kLitFalse;
    for (unsigned i = 0; i < 4; ++i) {
      const auto leaf = (perm >> (2 * i)) & 3u;
      map[1 + i] = leaf < cut.size ? (cut.node[leaf] << 1) ^ ((phase >> i) & 1u) : kLitFalse;
    }
    const auto* program_edges = s.library + s.library[kLibraryEdges] + (rec & 0xffffu);
    const auto nodes = (rec >> 16) & 0xffu;
    for (unsigned k = 0; k < nodes; ++k) {
      const auto edge = program_edges[k];
      const Lit a = map[(edge & 0xffu) >> 1] ^ (edge & 1u);
      const Lit b = map[(edge >> 8) >> 1] ^ ((edge >> 8) & 1u);
      map[rwr::kSubgraphFirstNode + k] = emitter.make(a, b);
    }
    const auto root = rec >> 24;
    output = map[root >> 1] ^ (root & 1u) ^ ((phase >> 4) & 1u);
  } else {
    const bool negated = impl == kSopNegative;
    const auto tree = sop_tree<true>(s.table, cut.truth ^ (negated ? 0xffffu : 0u), times, cut.node, &emitter);
    output = tree.output ^ (negated ? 1u : 0u);
  }
  record.match = {node, 1 - static_cast<std::int32_t>(emitter.count), s.arrival[node], impl + 1, 0};
  record.output = output;
  record.and_count = emitter.count;
  winner_by_root[node] = index + 1;
  atomicAdd(&counters->new_ands, emitter.count);
}

// ---- small kernels ----------------------------------------------------------------------

__global__ void initialize(State s) {
  const NodeId node = thread_index();
  if (node >= s.g.node_count) return;
  const bool input = node < s.g.first_and;
  s.arrival[node] = s.arrival2[node] = input ? 0u : kUnset;
  s.flow[node] = s.flow2[node] = 0.f;
  s.required[node] = s.fastest[node] = kFree;
  s.pending[node] = 0;
  s.choice[node] = 0;
}

__global__ void count_uses(State s) {
  const NodeId node = s.g.first_and + thread_index();
  if (node >= s.g.node_count) return;
  const NodeId fanins[2] = {s.g.fanin0[node] >> 1, s.g.fanin1[node] >> 1};
  for (const NodeId id : fanins) {
    if (id >= s.g.first_and) atomicAdd(s.pending + id, 1u);
  }
}

__global__ void output_arrival(State s, const std::uint32_t* arrival, std::uint32_t* depth) {
  const auto i = thread_index();
  if (i < s.g.po_count) atomicMax(depth, arrival[s.g.pos[i] >> 1]);
}

__global__ void require_outputs(State s, std::uint32_t target) {
  const auto i = thread_index();
  if (i >= s.g.po_count) return;
  const NodeId node = s.g.pos[i] >> 1;
  if (node < s.g.first_and) return;
  atomicMin(s.required + node, target);
  atomicMin(s.fastest + node, target);
}

__global__ void mark_outputs(State s) {
  const auto i = thread_index();
  if (i >= s.g.po_count) return;
  const NodeId node = s.g.pos[i] >> 1;
  if (node >= s.g.first_and) s.fastest[node] = 1;
}

// One replacement per node of the chosen cover that does not keep its AND.
__global__ void emit(State s, bool recovered, ReplacementRecord* records,
                     std::uint32_t* winner_by_root) {
  const NodeId node = s.g.first_and + thread_index();
  if (node >= s.g.node_count) return;
  const auto in_cover = recovered ? s.fastest[node] != 0 : s.required[node] != kFree;
  const auto slot = (s.choice[node] >> (recovered ? 8 : 4)) & 15u;
  if (!in_cover || slot == 0) return;
  const auto* arrival = recovered ? s.arrival2 : s.arrival;
  const auto cut = load_cut(s, node, slot);
  std::uint32_t times[kMaxCutLeaves] = {};
  for (unsigned i = 0; i < cut.size; ++i) times[i] = arrival[cut.node[i]];
  const auto chosen = evaluate(s.table, cut.truth, times);
  const auto index = atomicAdd(&s.counters->emitted, 1u);
  auto& record = records[index];
  Emitter emitter{record.ands, s.g.node_count, 0};
  const auto tree = sop_tree<true>(s.table, cut.truth ^ (chosen.negated ? 0xffffu : 0u), times,
                                   cut.node, &emitter);
  record.match = {node, 1 - static_cast<std::int32_t>(emitter.count), tree.delay, slot, 0};
  record.output = tree.output ^ (chosen.negated ? 1u : 0u);
  record.and_count = emitter.count;
  winner_by_root[node] = index + 1;
  atomicAdd(&s.counters->new_ands, emitter.count);
}

// For every 4-input function and `samples` arrival vectors: the tree the commit would build
// computes the function, has the ANDs and the arrival evaluate_time predicts, and every leaf
// arrives at least its depth before the output.
__global__ void check_trees(const unsigned long long* table, std::uint32_t samples,
                            std::uint32_t seed, unsigned long long* failures) {
  const auto truth = thread_index();
  if (truth > 0xffffu) return;
  for (std::uint32_t sample = 0; sample < samples; ++sample) {
    std::uint32_t arrival[kMaxCutLeaves];
    auto state = (truth * 0x9E3779B9u) ^ (sample * 0x85EBCA6Bu) ^ seed;
    for (auto& time : arrival) {
      state = state * 1664525u + 1013904223u;
      // Mostly close times, sometimes far apart.
      time = (state >> 8) % ((state >> 28) < 4 ? 40u : 4u);
    }
    const NodeId leaves[kMaxCutLeaves] = {1, 2, 3, 4};
    const auto fast = evaluate_time(table, truth, arrival);
    const auto slow = evaluate(table, truth, arrival);
    bool ok = fast.delay == slow.delay && fast.negated == slow.negated &&
              (fast.delay == kUnset || fast.area == slow.area);
    if (ok && slow.delay != kUnset) {
      Lit ands[2 * kMaxLocal];
      Emitter emitter{ands, 5, 0};
      const auto tree = sop_tree<true>(table, truth ^ (slow.negated ? 0xffffu : 0u), arrival, leaves,
                                       &emitter);
      unsigned value[5 + kMaxLocal] = {0, 0xAAAA, 0xCCCC, 0xF0F0, 0xFF00};
      std::uint32_t level[5 + kMaxLocal] = {0, arrival[0], arrival[1], arrival[2], arrival[3]};
      const auto read = [&](Lit lit) { return (value[lit >> 1] ^ (lit & 1u ? 0xffffu : 0u)) & 0xffffu; };
      for (unsigned k = 0; k < emitter.count; ++k) {
        value[5 + k] = read(ands[2 * k]) & read(ands[2 * k + 1]);
        level[5 + k] = 1 + max(level[ands[2 * k] >> 1], level[ands[2 * k + 1] >> 1]);
      }
      const auto output = tree.output ^ (slow.negated ? 1u : 0u);
      ok = emitter.count == slow.area && read(output) == truth && level[output >> 1] == slow.delay;
      for (unsigned v = 0; v < kMaxCutLeaves; ++v)
        if (slow.depth[v] != kAbsent) ok &= arrival[v] + slow.depth[v] <= slow.delay;
    }
    if (!ok) atomicAdd(failures, 1ull);
  }
}

}  // namespace

Result<std::uint64_t> detail::check_sop_trees(std::uint32_t samples, std::uint32_t seed) {
  const auto table = build_table();
  WordBuffer buffer;
  if (auto status = buffer.reserve(table.size() * 2 + 2); !status) return backend_error(status);
  auto* failures = reinterpret_cast<unsigned long long*>(buffer.data() + table.size() * 2);
  if (auto status = copy_and_wait(buffer.data(), table.data(), table.size() * sizeof(table[0]),
                                  cudaMemcpyHostToDevice, nullptr);
      !status) return backend_error(status);
  if (auto status = check(cudaMemset(failures, 0, sizeof(*failures)), "clear failures"); !status)
    return backend_error(status);
  check_trees<<<blocks(1u << 16), kBlockSize>>>(
      reinterpret_cast<const unsigned long long*>(buffer.data()), samples, seed, failures);
  std::uint64_t count = 0;
  if (auto status = check(cudaGetLastError(), "check_trees"); !status) return backend_error(status);
  if (auto status = copy_and_wait(&count, failures, sizeof(count), cudaMemcpyDeviceToHost, nullptr);
      !status) return backend_error(status);
  return count;
}

void RewriteEngine::SopBalanceDeleter::operator()(detail::SopBalance* work) const { delete work; }

Result<Snapshot> RewriteEngine::sop_balance(const Aig* input, std::uint32_t max_depth,
                                            const SopBalanceOptions& options,
                                            std::vector<SopBalanceStats>* profile) {
  if (profile) profile->clear();
  return tracked([&] {
    auto result =
        with_memory_retry([&]() { return sop_balance_impl(input, max_depth, options, profile); });
    if (sop_balance_) static_cast<void>(sop_balance_->discard());
    return result;
  });
}

Status RewriteEngine::sop_balance_round(DeviceAig& graph, const SopBalanceOptions& options,
                                        SopBalanceStats& stats, bool timed) {
  auto& work = *sop_balance_;
  const auto g = graph.view();
  const auto ands = g.node_count - g.first_and;
  auto phase = Clock::now();
  const auto lap = [&](std::uint64_t& out, const char* what) -> Status {
    if (!timed) return {};
    if (auto status = detail::check(cudaStreamSynchronize(nullptr), what); !status) return status;
    out = ns_since(phase);
    phase = Clock::now();
    return {};
  };
  evaluator_.selected_view_ = {};

  if (auto status = prepare_schedule(graph, analysis_); !status) return status;
  if (!work.table.data()) {
    const auto table = build_table();
    if (auto status = work.table.reserve(table.size() * 2); !status) return status;
    if (auto status = detail::copy_and_wait(work.table.data(), table.data(),
                                            table.size() * sizeof(table[0]),
                                            cudaMemcpyHostToDevice, nullptr);
        !status) return status;
  }
  const std::size_t n = g.node_count;
  constexpr std::size_t cut_words = kStoredCuts * kCutWords;
  if (auto status = work.nodes.reserve_released((kNodeArrays + cut_words) * n + kCounterWords);
      !status) return status;
  // The counters come first: they hold 64-bit words.
  auto* counters = reinterpret_cast<Counters*>(work.nodes.data());
  auto* base = work.nodes.data() + kCounterWords;
  const State s{g,
                graph.and_by_level_,
                analysis_.view().fanout,
                base + kNodeArrays * n,
                reinterpret_cast<const unsigned long long*>(work.table.data()),
                base,
                reinterpret_cast<float*>(base + n),
                base + 2 * n,
                base + 3 * n,
                base + 4 * n,
                reinterpret_cast<float*>(base + 5 * n),
                base + 6 * n,
                base + 7 * n,
                counters};
  const auto walkers = detail::scaled_tile_blocks(ands);
  // Every node of the forward walk merges and evaluates up to 81 cut pairs. Two blocks per
  // multiprocessor keep the RTX 4090 busiest: twenty 140 ms against 169 ms with the grid of
  // the light walks; the deep graphs do not change.
  int device = 0, processors = 0;
  if (auto status = detail::check(cudaGetDevice(&device), "cudaGetDevice"); !status) return status;
  if (auto status = detail::check(
          cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device),
          "cudaDeviceGetAttribute"); !status) return status;
  const auto walkers_heavy = 2u * static_cast<std::uint32_t>(processors);
  const auto po_blocks = std::max(1u, blocks(g.po_count));
  if (auto status = detail::check(cudaMemsetAsync(counters, 0, sizeof(Counters)), "clear counters");
      !status) return status;
  initialize<<<blocks(g.node_count), kBlockSize>>>(s);
  fastest_walk<<<std::min(walkers_heavy, std::max(1u, blocks(ands))), kBlockSize>>>(s);
  output_arrival<<<po_blocks, kBlockSize>>>(s, s.arrival, &counters->best_depth);
  if (auto status = launched("sopbalance fastest arrivals"); !status) return status;
  std::uint32_t best = 0;
  if (auto status = detail::copy_and_wait(&best, &counters->best_depth, sizeof(best),
                                          cudaMemcpyDeviceToHost, nullptr);
      !status) return status;
  stats.best_depth = best;
  stats.target = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(graph.depth(), std::uint64_t{best} + options.relax));
  if (stats.target >= graph.depth()) return lap(stats.select_ns, "GPU sopbalance");

  // ---- the two covers.
  require_outputs<<<po_blocks, kBlockSize>>>(s, stats.target);
  count_uses<<<blocks(ands), kBlockSize>>>(s);
  required_walk<<<walkers, kBlockSize>>>(s);
  recover_walk<<<walkers, kBlockSize>>>(s);
  output_arrival<<<po_blocks, kBlockSize>>>(s, s.arrival2, &counters->recovered_depth);
  if (auto status = launched("sopbalance covers"); !status) return status;
  if (auto status = detail::check(cudaMemsetAsync(s.fastest, 0, n * sizeof(std::uint32_t)),
                                  "clear cover marks"); !status) return status;
  if (auto status = detail::check(cudaMemsetAsync(s.pending, 0, n * sizeof(std::uint32_t)),
                                  "clear uses"); !status) return status;
  mark_outputs<<<po_blocks, kBlockSize>>>(s);
  count_uses<<<blocks(ands), kBlockSize>>>(s);
  recovered_walk<<<walkers, kBlockSize>>>(s);
  if (auto status = launched("sopbalance recovered cover"); !status) return status;
  Counters summary;
  if (auto status = detail::copy_and_wait(&summary, counters, sizeof(summary),
                                          cudaMemcpyDeviceToHost, nullptr);
      !status) return status;
  stats.cost_required = summary.cost[0];
  stats.cost_recovered = summary.cost[1];
  // The required cover meets the target by construction; the recovered one only when every
  // node found a candidate in time.
  const bool recovered =
      summary.recovered_depth <= stats.target && summary.cost[1] < summary.cost[0];
  stats.cover = recovered ? 2 : 1;
  const auto count = summary.records[recovered ? 1 : 0];
  stats.rebuilt = count;
  if (!count) return lap(stats.select_ns, "GPU sopbalance");

  // ---- the replacements, as a selection for the commit.
  constexpr auto record_size = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
  if (auto status = evaluator_.selected_.reserve_released(std::size_t{count} * record_size + n + 1);
      !status) return status;
  auto* winner_by_root = evaluator_.selected_.data();
  auto* candidate_count = winner_by_root + n;
  auto* records = reinterpret_cast<ReplacementRecord*>(candidate_count + 1);
  if (auto status = detail::check(cudaMemsetAsync(winner_by_root, 0, n * sizeof(std::uint32_t)),
                                  "clear sopbalance winners"); !status) return status;
  if (auto status = detail::check(cudaMemcpyAsync(candidate_count, &counters->records[recovered ? 1 : 0],
                                                  sizeof(std::uint32_t), cudaMemcpyDeviceToDevice),
                                  "copy sopbalance count"); !status) return status;
  emit<<<blocks(ands), kBlockSize>>>(s, recovered, records, winner_by_root);
  if (auto status = launched("sopbalance replacements"); !status) return status;
  std::uint32_t new_ands = 0;
  if (auto status = detail::copy_and_wait(&new_ands, &counters->new_ands, sizeof(new_ands),
                                          cudaMemcpyDeviceToHost, nullptr);
      !status) return status;
  evaluator_.selected_view_ = {candidate_count, candidate_count, records, winner_by_root, 0,
                               ~0u, new_ands};
  return lap(stats.select_ns, "GPU sopbalance");
}

Status RewriteEngine::area_cover_round(DeviceAig& graph, std::uint32_t bound,
                                       SopBalanceStats& stats, bool timed) {
  auto& work = *sop_balance_;
  const auto g = graph.view();
  const auto ands = g.node_count - g.first_and;
  auto phase = Clock::now();
  const auto lap = [&](std::uint64_t& out, const char* what) -> Status {
    if (!timed) return {};
    if (auto status = detail::check(cudaStreamSynchronize(nullptr), what); !status) return status;
    out = ns_since(phase);
    phase = Clock::now();
    return {};
  };
  evaluator_.selected_view_ = {};

  if (auto status = prepare_schedule(graph, analysis_); !status) return status;
  if (!work.table.data()) {
    const auto table = build_table();
    if (auto status = work.table.reserve(table.size() * 2); !status) return status;
    if (auto status = detail::copy_and_wait(work.table.data(), table.data(),
                                            table.size() * sizeof(table[0]),
                                            cudaMemcpyHostToDevice, nullptr);
        !status) return status;
  }
  if (!work.library.data()) {
    const auto library = build_library();
    if (library.empty()) return std::unexpected("cover library offsets exceed 16 bits");
    if (auto status = work.library.reserve(library.size()); !status) return status;
    if (auto status = detail::copy_and_wait(work.library.data(), library.data(),
                                            library.size() * sizeof(library[0]),
                                            cudaMemcpyHostToDevice, nullptr);
        !status) return status;
  }
  const std::size_t n = g.node_count;
  constexpr std::size_t cut_words = kStoredCuts * kCutWords;
  constexpr std::size_t counter_words = sizeof(AreaCounters) / sizeof(std::uint32_t);
  constexpr std::size_t node_arrays = 7;
  if (auto status = work.nodes.reserve_released((node_arrays + kBestWords + cut_words) * n + counter_words);
      !status) return status;
  auto* counters = reinterpret_cast<AreaCounters*>(work.nodes.data());
  auto* base = work.nodes.data() + counter_words;
  State s{g,
          graph.and_by_level_,
          analysis_.view().fanout,
          base + (node_arrays + kBestWords) * n,
          reinterpret_cast<const unsigned long long*>(work.table.data()),
          base,
          reinterpret_cast<float*>(base + n),
          base + 2 * n,
          nullptr,
          nullptr,
          nullptr,
          base + 3 * n,
          base + 4 * n,
          nullptr};
  s.library = work.library.data();
  s.refs = reinterpret_cast<int*>(base + 5 * n);
  s.estimate = reinterpret_cast<float*>(base + 6 * n);
  s.best = base + node_arrays * n;
  const auto walkers = detail::scaled_tile_blocks(ands);
  int device = 0, processors = 0;
  if (auto status = detail::check(cudaGetDevice(&device), "cudaGetDevice"); !status) return status;
  if (auto status = detail::check(
          cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device),
          "cudaDeviceGetAttribute"); !status) return status;
  const auto walkers_heavy = std::min(2u * static_cast<std::uint32_t>(processors), std::max(1u, blocks(ands)));
  const auto po_blocks = std::max(1u, blocks(g.po_count));

  const auto forward = [&](AreaMode mode) -> Status {
    if (auto status = detail::check(cudaMemsetAsync(&counters->tiles, 0, sizeof(std::uint32_t)),
                                    "clear tiles"); !status) return status;
    if (mode != AreaMode::delay) area_unset<<<blocks(ands), kBlockSize>>>(s);
    area_forward<<<walkers_heavy, kBlockSize>>>(s, mode, counters);
    return launched("cover forward walk");
  };
  const auto cover = [&]() -> Status {
    if (auto status = detail::check(cudaMemsetAsync(counters, 0, sizeof(AreaCounters)),
                                    "clear cover counters"); !status) return status;
    area_clear<<<blocks(g.node_count), kBlockSize>>>(s);
    count_uses<<<blocks(ands), kBlockSize>>>(s);
    area_outputs<<<po_blocks, kBlockSize>>>(s, bound, counters);
    area_cover<<<walkers, kBlockSize>>>(s, counters);
    return launched("cover walk");
  };

  area_initialize<<<blocks(g.node_count), kBlockSize>>>(s);
  // Delay first, so every output has a required time; then area flow twice and exact area
  // twice. Fewer passes leave more LUTs, and the gain of a third pass of either kind is small.
  constexpr AreaMode plan[] = {AreaMode::delay, AreaMode::flow, AreaMode::flow, AreaMode::exact,
                               AreaMode::exact};
  for (const auto mode : plan) {
    if (auto status = forward(mode); !status) return status;
    if (auto status = cover(); !status) return status;
  }
  AreaCounters summary{};
  if (auto status = detail::copy_and_wait(&summary, counters, sizeof(summary),
                                          cudaMemcpyDeviceToHost, nullptr); !status) return status;
  stats.target = bound;
  stats.best_depth = summary.depth;
  stats.cost_required = summary.luts;
  stats.cover = 3;
  const auto count = summary.records;
  // A late node or a cover above the bound leaves the graph unchanged; nothing is rebuilt.
  if (!count || summary.late || summary.depth > bound) return lap(stats.select_ns, "GPU cover");
  stats.rebuilt = count;

  constexpr auto record_size = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
  if (auto status = evaluator_.selected_.reserve_released(std::size_t{count} * record_size + n + 1);
      !status) return status;
  auto* winner_by_root = evaluator_.selected_.data();
  auto* candidate_count = winner_by_root + n;
  auto* records = reinterpret_cast<ReplacementRecord*>(candidate_count + 1);
  if (auto status = detail::check(cudaMemsetAsync(winner_by_root, 0, n * sizeof(std::uint32_t)),
                                  "clear cover winners"); !status) return status;
  if (auto status = detail::check(cudaMemcpyAsync(candidate_count, &counters->records,
                                                  sizeof(std::uint32_t), cudaMemcpyDeviceToDevice),
                                  "copy cover count"); !status) return status;
  area_emit<<<blocks(ands), kBlockSize>>>(s, records, winner_by_root, counters);
  if (auto status = launched("cover replacements"); !status) return status;
  std::uint32_t new_ands = 0;
  if (auto status = detail::copy_and_wait(&new_ands, &counters->new_ands, sizeof(new_ands),
                                          cudaMemcpyDeviceToHost, nullptr);
      !status) return status;
  evaluator_.selected_view_ = {candidate_count, candidate_count, records, winner_by_root, 0,
                               ~0u, new_ands};
  return lap(stats.select_ns, "GPU cover");
}

Result<Snapshot> RewriteEngine::sop_balance_impl(const Aig* input, std::uint32_t max_depth,
                                                 const SopBalanceOptions& options,
                                                 std::vector<SopBalanceStats>* profile) {
  if (profile) profile->clear();
  int current = input ? -1 : published_;
  auto free_slot = [&] {
    for (int slot = 0; slot < static_cast<int>(graphs_.size()); ++slot) {
      if (slot != published_ && slot != current) return slot;
    }
    std::unreachable();
  };
  if (current < 0 && !input) return invalid("GPU sopbalance has no snapshot");
  if (current >= 0 && max_depth < graphs_[current].depth())
    return invalid("max depth is below the current depth");
  if (!sop_balance_) sop_balance_.reset(new detail::SopBalance);

  for (std::uint32_t round = 0; options.rounds == 0 || round < options.rounds; ++round) {
    const auto start = Clock::now();
    SopBalanceStats stats;
    const bool fresh = current < 0;
    if (fresh) {
      current = free_slot();
      if (auto uploaded = upload_input(*input, current); !uploaded)
        return std::unexpected(uploaded.error());
    }
    auto& graph = graphs_[current];
    if (auto status = analyze_current(graph); !status) {
      if (fresh) drop_input(current);
      return backend_error(status);
    }
    if (fresh) {
      if (auto admitted = admit_analyzed_input(current, max_depth); !admitted)
        return std::unexpected(admitted.error());
    }
    stats.ands_before = stats.ands_after = graph.view().node_count - graph.view().first_and;
    stats.depth_before = stats.depth_after = graph.depth();
    if (!stats.ands_before) break;
    if (auto status = options.area ? area_cover_round(graph, max_depth, stats, profile != nullptr)
                                   : options.leaves > 4
                                         ? sop_balance_round_wide(graph, options, stats, profile != nullptr)
                                         : sop_balance_round(graph, options, stats, profile != nullptr);
        !status) return backend_error(status);
    // The commit does not read the cuts or the per-node arrays. WordBuffer::discard waits for
    // the kernels that read them.
    if (auto status = sop_balance_->discard(); !status) return backend_error(status);

    const auto selected = evaluator_.selected_view();
    if (selected.records) {
      const auto commit_start = Clock::now();
      const int next_slot = free_slot();
      auto& next = graphs_[next_slot];
      ranked_commit_.enabled = analysis_.ranked_revision_ == graph.revision_;
      ranked_commit_.has_pruned = false;
      AigView view;
      detail::CommitResult result;
      if (auto status = detail::commit_device(graph.view(), analysis_.view(), selected,
              graph.depth(), stats.target, detail::DepthRetry::none, evaluator_.results_,
              scan_scratch_, next.storage_, view, result, &ranked_commit_);
          !status) return backend_error(status);
      evaluator_.selected_view_ = {};
      if (result.unresolved) return invalid("GPU commit could not resolve sopbalance replacements");
      if (result.depth > stats.target) return invalid("sopbalance missed its target depth");
      next.set_resident(view, result.depth);
      if (result.ranked) ranked_commit_.seed_revision = next.revision_;
      current = next_slot;
      stats.ands_after = view.node_count - view.first_and;
      stats.depth_after = result.depth;
      if (profile) {
        if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU sopbalance commit");
            !status) return backend_error(status);
        stats.commit_ns = ns_since(commit_start);
      }
    }
    stats.total_ns = ns_since(start);
    if (profile) profile->push_back(stats);
    // `restructure --area` is always one round.
    if (options.area || stats.depth_after >= stats.depth_before) break;
  }

  const auto ands = graphs_[current].view().node_count - graphs_[current].view().first_and;
  if (auto status = evaluator_.release_pass(ands >= detail::kSparseCandidateAnds); !status)
    return backend_error(status);
  published_ = current;
  return Snapshot{ands, graphs_[current].depth()};
}

}  // namespace aig::gpu
