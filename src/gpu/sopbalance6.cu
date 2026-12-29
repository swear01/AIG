// Depth-oriented restructuring by balanced sums of products over 5- and 6-input cuts
// (`restructure -K 5|6`), after Mishchenko et al., "Delay Optimization Using SOP Balancing",
// ICCAD 2011 (ABC `if -g -K 6 -C 8`). The passes and covers are those of sopbalance.cu; this
// file differs in what a cut holds and how its cover is found:
//
//   * a cut keeps up to six leaves and a 64-bit truth table;
//   * the irredundant cover of a cut comes from the iterative Minato-Morreale ISOP of the
//     refactor pass, in both polarities, instead of a table of all 4-input functions; the
//     variables of each cube are kept in a hash table keyed by truth table, shared by the
//     walks and the commit of the round;
//   * a cover of more than kMaxLocal ANDs is not a candidate (a replacement holds that many).
//
// The two files share no kernels: the 4-input pass is table driven and `restructure --area` builds on its
// cut layout, so a common template would couple them for no saving at run time.
#include <cooperative_groups.h>
#include <cstdio>
#include <algorithm>
#include <bit>
#include <chrono>
#include <vector>

#include "commit.cuh"
#include "gpu/rewrite.hpp"
#include "internal.cuh"
#include "refactor/factor.hpp"
#include "rwr/rwr.hpp"
#include "sopbalance.cuh"
#include "tiles.cuh"

namespace aig::gpu {
namespace {

using detail::blocks;
using detail::DeviceAtomic;
using detail::kBlockSize;
using detail::thread_index;
using Clock = std::chrono::steady_clock;
using Word = std::uint64_t;

std::uint64_t ns_since(Clock::time_point t) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
}

std::unexpected<Error> backend_error(const Status& status) {
  return std::unexpected(Error{ErrorCode::kUnsupported, status.error()});
}

Status launched(const char* kernel) { return detail::check(cudaGetLastError(), kernel); }

constexpr std::uint32_t kUnset = ~0u;   // arrival not known yet
constexpr std::uint32_t kFree = ~0u;    // no required time: the node is not in the cover
constexpr std::uint8_t kAbsent = 0xff;  // a leaf the tree does not read
// A replacement holds at most this many ANDs; larger covers are not candidates.
constexpr unsigned kMaxLocal = rwr::kMaxSubgraphNodes;
constexpr unsigned kLeaves = 6;
constexpr unsigned kMaxCubes = kMaxLocal;  // a cover of more cubes needs more ANDs

// ---- truth tables over up to six variables ----------------------------------------------

// The positions of the table where variable i is one.
__device__ Word variable(unsigned i) {
  switch (i) {
    case 0: return 0xAAAAAAAAAAAAAAAAull;
    case 1: return 0xCCCCCCCCCCCCCCCCull;
    case 2: return 0xF0F0F0F0F0F0F0F0ull;
    case 3: return 0xFF00FF00FF00FF00ull;
    case 4: return 0xFFFF0000FFFF0000ull;
    default: return 0xFFFFFFFF00000000ull;
  }
}

// The table with variables i < j exchanged.
__device__ Word swap_variables(Word x, unsigned i, unsigned j) {
  const unsigned shift = (1u << j) - (1u << i);
  const Word t = (x ^ (x >> shift)) & variable(i) & ~variable(j);
  return x ^ t ^ (t << shift);
}

__device__ bool reads(Word x, unsigned i) {
  return (((x >> (1u << i)) ^ x) & ~variable(i)) != 0;
}

// ---- covers and balanced trees ----------------------------------------------------------

// A cover of at most kMaxCubes cubes. The ISOP stops at the first cube past that.
struct Cubes {
  unsigned count = 0;             // cubes pushed; more than kMaxCubes means too many
  std::uint16_t cube[kMaxCubes];  // two bits per variable: 01 negative literal, 10 positive
  __device__ void push(std::uint32_t c) {
    if (count < kMaxCubes) cube[count] = static_cast<std::uint16_t>(c);
    ++count;
  }
  __device__ bool overflow() const { return count > kMaxCubes; }
};

__device__ unsigned literals(unsigned cube) { return __popc((cube | (cube >> 1)) & 0x555u); }

// The irredundant cover of `truth`, a function of its first `vars` variables. False when it
// has more cubes than kMaxCubes.
__device__ bool cover_of(Word truth, unsigned vars, Cubes& out) {
  out.count = 0;
  refactor_detail::sop::isop_word(truth, truth, vars, 0, out);
  return !out.overflow();
}

__device__ unsigned cover_area(const Cubes& cubes) {
  unsigned area = cubes.count - 1;
  for (unsigned c = 0; c < cubes.count; ++c) area += literals(cubes.cube[c]) - 1;
  return area;
}

struct Signal {
  std::uint32_t time;
  std::uint8_t depth[kLeaves];  // levels between each leaf and this signal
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
    for (unsigned k = 0; k < kLeaves; ++k) {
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
  std::uint8_t depth[kLeaves];
  Lit output = 0;
};

// The tree of `cubes`, a cover of at most kMaxLocal ANDs over `vars` variables, for leaves
// arriving at `arrival`. Without Emit only the variables of each cube matter.
template <bool Emit>
__device__ Tree cubes_tree(const Cubes& cubes, unsigned vars, const std::uint32_t* arrival,
                           const NodeId* leaves, Emitter* emitter) {
  Tree tree;
  for (auto& d : tree.depth) d = kAbsent;
  tree.area = cover_area(cubes);
  Signal products[kMaxCubes];
  for (unsigned c = 0; c < cubes.count; ++c) {
    Signal lits[kLeaves];
    unsigned n = 0;
    for (unsigned v = 0; v < vars; ++v) {
      const auto bits = (cubes.cube[c] >> (2 * v)) & 3u;
      if (!bits) continue;
      auto& s = lits[n++];
      s.time = arrival[v];
      for (auto& d : s.depth) d = kAbsent;
      s.depth[v] = 0;
      s.lit = 0;
      if constexpr (Emit) s.lit = (leaves[v] << 1) | (bits == 2 ? 0u : 1u);
    }
    products[c] = join<Emit>(lits, n, false, emitter);
  }
  const auto sum = join<Emit>(products, cubes.count, true, emitter);
  tree.delay = sum.time;
  for (unsigned k = 0; k < kLeaves; ++k) tree.depth[k] = sum.depth[k];
  tree.output = sum.lit;
  return tree;
}

// The tree of the cover of `truth` (a function of `vars` variables) for leaves arriving at
// `arrival`.
template <bool Emit>
__device__ Tree sop_tree(Word truth, unsigned vars, const std::uint32_t* arrival,
                         const NodeId* leaves, Emitter* emitter) {
  Tree tree;
  for (auto& d : tree.depth) d = kAbsent;
  if (truth == 0 || truth == ~Word{0}) {
    tree.delay = 0;
    tree.output = truth ? kLitTrue : kLitFalse;
    return tree;
  }
  Cubes cubes;
  if (!cover_of(truth, vars, cubes)) return tree;
  if (cover_area(cubes) > kMaxLocal) {
    tree.area = cover_area(cubes);
    return tree;
  }
  return cubes_tree<Emit>(cubes, vars, arrival, leaves, emitter);
}

// The covers of a function in both polarities, as far as timing needs them: the variables
// of each cube, in the order of the cover. The walks time and build trees from it; only the
// commit reads the literals, from another ISOP of the polarity it builds.
constexpr std::uint8_t kNoCover = 0xff;  // more than kMaxLocal ANDs: not a candidate
struct alignas(4) CoverShape {
  std::uint8_t count[2];  // cubes of the positive and the negative cover; 0 a constant
  std::uint8_t pad[2];
  std::uint8_t support[2][kMaxCubes];
};

__device__ CoverShape shape_of(Word truth, unsigned vars) {
  CoverShape shape;
  shape.pad[0] = shape.pad[1] = 0;
  for (unsigned polarity = 0; polarity < 2; ++polarity) {
    const Word f = polarity ? ~truth : truth;
    auto& count = shape.count[polarity];
    if (f == 0 || f == ~Word{0}) {
      count = 0;
      continue;
    }
    Cubes cubes;
    if (!cover_of(f, vars, cubes) || cover_area(cubes) > kMaxLocal) {
      count = kNoCover;
      continue;
    }
    count = static_cast<std::uint8_t>(cubes.count);
    for (unsigned c = 0; c < cubes.count; ++c) {
      const unsigned cube = cubes.cube[c];
      unsigned vars_of = 0;
      for (unsigned v = 0; v < kLeaves; ++v)
        if ((cube >> (2 * v)) & 3u) vars_of |= 1u << v;
      shape.support[polarity][c] = static_cast<std::uint8_t>(vars_of);
    }
  }
  return shape;
}

// Shapes by truth table. A cut's table is over all six variables, the ones past its leaf
// count repeating (variable(0) for one leaf, and merge_truth keeps that form), and it reads
// exactly variables 0 .. size - 1. So the table fixes the leaf count and alone is the key.
// Many cuts share a function. A hit saves two ISOPs. Writing the key claims a slot and
// `ready` publishes it. A lookup that finds its key still being written or runs out
// of probes computes the same shape locally.
struct alignas(8) ShapeEntry {
  Word key;  // 0: free (a constant is never looked up)
  std::uint32_t ready;
  CoverShape shape;
};
constexpr unsigned kShapeProbes = 8;
static_assert(std::has_single_bit(kShapeProbes));
constexpr unsigned kMaxShapeBits = 20;  // 48 MiB at 48 bytes per entry

struct ShapeCache {
  ShapeEntry* entries;
  std::uint32_t mask;  // entries - 1, a power of two less one
  unsigned shift;     // take the high log2(entries) bits of the product
};

__device__ CoverShape cached_shape(ShapeCache cache, Word truth, unsigned vars) {
  if (truth == 0 || truth == ~Word{0}) return shape_of(truth, vars);
  // Use the high bits so every truth-table bit affects the starting slot.
  // An odd stride from a separate bit range visits distinct slots even when
  // many keys start at the same index (the capacity is a power of two).
  const Word mixed = truth * 0x9E3779B97F4A7C15ull;
  const auto hash = static_cast<std::uint32_t>(mixed >> cache.shift);
  const auto step = static_cast<std::uint32_t>(mixed >> (64 - 2 * kMaxShapeBits)) | 1u;
  for (unsigned probe = 0; probe < kShapeProbes; ++probe) {
    auto& entry = cache.entries[(hash + probe * step) & cache.mask];
    cuda::atomic_ref<Word, cuda::thread_scope_device> slot_key(entry.key);
    auto key = slot_key.load(cuda::memory_order_relaxed);
    bool owner = false;
    if (key == 0) owner = slot_key.compare_exchange_strong(key, truth, cuda::memory_order_relaxed);
    if (owner) {
      const auto shape = shape_of(truth, vars);
      entry.shape = shape;
      DeviceAtomic(entry.ready).store(1u, cuda::memory_order_release);
      return shape;
    }
    if (key != truth) continue;
    if (DeviceAtomic(entry.ready).load(cuda::memory_order_acquire)) return entry.shape;
    break;
  }
  return shape_of(truth, vars);
}

// The cubes of one polarity of `shape` with every literal positive: enough for timing.
__device__ void shape_cubes(const CoverShape& shape, unsigned polarity, Cubes& cubes) {
  cubes.count = shape.count[polarity];
  for (unsigned c = 0; c < cubes.count; ++c) {
    unsigned cube = 0;
    const unsigned vars_of = shape.support[polarity][c];
    for (unsigned v = 0; v < kLeaves; ++v)
      if ((vars_of >> v) & 1u) cube |= 2u << (2 * v);
    cubes.cube[c] = static_cast<std::uint16_t>(cube);
  }
}

// sop_tree<false> of one polarity of `shape`.
__device__ Tree shape_tree(const CoverShape& shape, unsigned polarity, unsigned vars,
                           const std::uint32_t* arrival) {
  const auto count = shape.count[polarity];
  if (count == 0 || count == kNoCover) {
    Tree tree;
    for (auto& d : tree.depth) d = kAbsent;
    if (count == 0) tree.delay = 0;
    return tree;
  }
  Cubes cubes;
  shape_cubes(shape, polarity, cubes);
  return cubes_tree<false>(cubes, vars, arrival, nullptr, nullptr);
}

// evaluate() from the stored shape.
__device__ Tree evaluate(const CoverShape& shape, unsigned vars, const std::uint32_t* arrival) {
  auto positive = shape_tree(shape, 0, vars, arrival);
  auto negative = shape_tree(shape, 1, vars, arrival);
  negative.negated = true;
  if (negative.delay < positive.delay ||
      (negative.delay == positive.delay && negative.area < positive.area))
    return negative;
  return positive;
}

// The faster polarity, then the smaller.
__device__ Tree evaluate(Word truth, unsigned vars, const std::uint32_t* arrival) {
  auto positive = sop_tree<false>(truth, vars, arrival, nullptr, nullptr);
  auto negative = sop_tree<false>(~truth, vars, arrival, nullptr, nullptr);
  negative.negated = true;
  if (negative.delay < positive.delay ||
      (negative.delay == positive.delay && negative.area < positive.area))
    return negative;
  return positive;
}

// Earliest-pair merging gives the least T with sum 2^(t_i - T) <= 1.
// With up to 16 inputs a leaf is at most 15 levels below the root. Raising
// earlier inputs to latest - 24 therefore cannot change any tree's arrival.
// Even 16 equal inputs sum to at most 2^28. For sum > 0, ceil(log2(sum))
// is the bit width of sum - 1.
__device__ std::uint32_t kraft_time(const std::uint32_t* times, unsigned n) {
  static_assert(kMaxCubes <= 16 && kLeaves <= 16);
  std::uint32_t latest = 0;
  for (unsigned i = 0; i < n; ++i) latest = max(latest, times[i]);
  std::uint32_t sum = 0;
  for (unsigned i = 0; i < n; ++i) sum += 1u << (24u - min(24u, latest - times[i]));
  return n ? latest + (32u - __clz(sum - 1) - 24u) : 0;
}

// Arrival and ANDs of one polarity of `shape`; delay kUnset when it is not a candidate.
__device__ void sop_time(const CoverShape& shape, unsigned polarity, unsigned vars,
                         const std::uint32_t* arrival, std::uint32_t& delay, std::uint32_t& area) {
  delay = kUnset;
  area = 0;
  const unsigned count = shape.count[polarity];
  if (count == kNoCover) return;
  if (count == 0) {
    delay = 0;
    return;
  }
  area = count - 1;
  std::uint32_t products[kMaxCubes];
  for (unsigned c = 0; c < count; ++c) {
    const unsigned vars_of = shape.support[polarity][c];
    area += __popc(vars_of) - 1;
    std::uint32_t lits[kLeaves];
    unsigned n = 0;
    for (unsigned v = 0; v < vars; ++v)
      if ((vars_of >> v) & 1u) lits[n++] = arrival[v];
    products[c] = kraft_time(lits, n);
  }
  delay = kraft_time(products, count);
}

// The same choice as evaluate(), without the tree.
__device__ Tree evaluate_time(const CoverShape& shape, unsigned vars, const std::uint32_t* arrival) {
  Tree positive, negative;
  sop_time(shape, 0, vars, arrival, positive.delay, positive.area);
  sop_time(shape, 1, vars, arrival, negative.delay, negative.area);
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
constexpr std::size_t kNodeArrays = 7;

// Choice word, written by its own node only: bits 0..3 the fastest candidate, 4..7 the
// choice of the required cover, 8..11 that of the recovered cover, 12..15 the stored cuts,
// 16..23 the ANDs of the recovered cover's choice.
// 0 is the plain AND, p > 0 is stored cut p - 1.
// At most this many cuts a node stores (`-C` less the plain AND); the choice word packs each
// slot in four bits.
constexpr unsigned kStoredCuts = 15;
constexpr unsigned kNoSlot = 16;  // no candidate qualifies
static_assert(kMaxLocal <= 0xff);
// A stored cut is its leaves, then its table. The size is not stored: stored_size finds it
// from the zeros past the last leaf.
// With six leaves that is 32 bytes, read as two 16-byte loads. With five the table's high
// word repeats the low one (variable 5 is not read): 24 bytes, three 8-byte loads.
constexpr unsigned kCutWords = kLeaves + 2;
constexpr unsigned kCutWords5 = 5 + 1;
static_assert(kCutWords * sizeof(std::uint32_t) == 2 * sizeof(uint4));
static_assert(kCutWords5 * sizeof(std::uint32_t) == 3 * sizeof(uint2));
struct State {
  AigView g;
  const NodeId* order;  // the ANDs by level
  const std::uint32_t* fanout;
  std::uint32_t* cuts;  // `stored` per AND, kCutWords each (kCutWords5 at -K 5), aligned
  std::uint32_t* arrival;
  float* flow;  // fastest cover; once the required walk is done, the recovered cover's
  std::uint32_t* required;  // required cover
  std::uint32_t* fastest;   // required times of the fastest cover; later the recovered cover's marks
  std::uint32_t* arrival2;  // recovered cover
  std::uint32_t* pending;
  std::uint32_t* choice;
  Counters* counters;
  unsigned limit;   // leaves of a cut: 5 or 6
  unsigned stored;  // cuts a node keeps, at most kStoredCuts
  ShapeCache cache;
};

struct Leaves {
  unsigned size;
  Word truth;
  NodeId node[kLeaves];
};

// The size of a stored cut. Its leaves are distinct and sorted, so only the first can be node
// 0 (the constant), and zeros follow the last leaf. A cut with no leaf has a constant table.
__device__ unsigned stored_size(const Leaves& cut) {
  for (unsigned v = kLeaves; v > 1; --v)
    if (cut.node[v - 1]) return v;
  return cut.node[0] || (cut.truth != 0 && cut.truth != ~Word{0}) ? 1 : 0;
}

// Only ANDs store cuts.
__device__ std::uint32_t* cut_at(const State& s, NodeId node, unsigned slot) {
  return s.cuts + ((std::size_t{node} - s.g.first_and) * s.stored + slot - 1) *
                      (s.limit == 5 ? kCutWords5 : kCutWords);
}

__device__ Leaves load_cut(const State& s, NodeId node, unsigned slot) {
  auto* at = cut_at(s, node, slot);
  Leaves cut;
  // store_cut wrote zeros past the size.
  if (s.limit == 5) {
    const auto* v = reinterpret_cast<const uint2*>(at);
    const uint2 a = v[0], b = v[1], c = v[2];
    cut.truth = c.y | (Word{c.y} << 32);
    cut.node[0] = a.x;
    cut.node[1] = a.y;
    cut.node[2] = b.x;
    cut.node[3] = b.y;
    cut.node[4] = c.x;
    cut.node[5] = 0;
  } else {
    const auto* v = reinterpret_cast<const uint4*>(at);
    const uint4 low = v[0], high = v[1];
    cut.truth = high.z | (Word{high.w} << 32);
    cut.node[0] = low.x;
    cut.node[1] = low.y;
    cut.node[2] = low.z;
    cut.node[3] = low.w;
    cut.node[4] = high.x;
    cut.node[5] = high.y;
  }
  cut.size = stored_size(cut);
  return cut;
}

// `cut` reads all its leaves and holds zeros past them, as merge_truth leaves it.
__device__ void store_cut(const State& s, NodeId node, unsigned slot, const Leaves& cut) {
  auto* at = cut_at(s, node, slot);
  const auto low = static_cast<std::uint32_t>(cut.truth);
  if (s.limit == 5) {
    auto* v = reinterpret_cast<uint2*>(at);
    v[0] = make_uint2(cut.node[0], cut.node[1]);
    v[1] = make_uint2(cut.node[2], cut.node[3]);
    v[2] = make_uint2(cut.node[4], low);
  } else {
    auto* v = reinterpret_cast<uint4*>(at);
    v[0] = make_uint4(cut.node[0], cut.node[1], cut.node[2], cut.node[3]);
    v[1] = make_uint4(cut.node[4], cut.node[5], low, static_cast<std::uint32_t>(cut.truth >> 32));
  }
}


struct Candidate {
  Tree tree;
  float flow = 0;
  Leaves cut;
  CoverShape shape;
  bool plain = false;  // the node's own AND; its depths are known
};

// Arrival, ANDs and area flow of a cut of shape `shape`. Its leaves are all read: merge
// drops the others. The depths of the leaves in the tree come from with_depths, for the
// chosen candidate only.
__device__ Candidate evaluate_cut(const Leaves& cut, const CoverShape& shape,
                                  const std::uint32_t* arrival, const float* flows) {
  Candidate c;
  c.cut = cut;
  c.shape = shape;
  std::uint32_t times[kLeaves] = {};
  for (unsigned i = 0; i < cut.size; ++i) times[i] = arrival[cut.node[i]];
  c.tree = evaluate_time(shape, cut.size, times);
  for (auto& d : c.tree.depth) d = kAbsent;
  if (c.tree.delay == kUnset) return c;
  c.flow = static_cast<float>(c.tree.area);
  for (unsigned i = 0; i < cut.size; ++i) c.flow += flows[cut.node[i]];
  return c;
}

// Fills the depth of every leaf in the tree the commit builds. The tree reaches the same
// arrival as evaluate_time.
__device__ void with_depths(Candidate& c, const std::uint32_t* arrival) {
  if (c.plain) return;
  std::uint32_t times[kLeaves] = {};
  for (unsigned i = 0; i < c.cut.size; ++i) times[i] = arrival[c.cut.node[i]];
  const auto tree = evaluate(c.shape, c.cut.size, times);
  for (unsigned k = 0; k < kLeaves; ++k) c.tree.depth[k] = tree.depth[k];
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
  const auto cut = load_cut(s, node, slot);
  return evaluate_cut(cut, cached_shape(s.cache, cut.truth, cut.size), arrival, flows);
}

__device__ unsigned slots(const State& s, NodeId node) { return 1 + ((s.choice[node] >> 12) & 15u); }

__device__ float per_use(const State& s, NodeId node, float flow) {
  return flow / static_cast<float>(max(1u, s.fanout[node]));
}

// The candidate of least flow whose arrival meets `limit`; ties go to the earlier one.
// Returns slot kNoSlot when none does.
__device__ unsigned cheapest(const State& s, NodeId node, std::uint32_t limit,
                             const std::uint32_t* arrival, const float* flows, Candidate& out) {
  unsigned chosen = kNoSlot;
  const auto count = slots(s, node);
  for (unsigned slot = 0; slot < count; ++slot) {
    const auto c = candidate(s, node, slot, arrival, flows);
    if (c.tree.delay == kUnset || c.tree.delay > limit) continue;
    if (chosen == kNoSlot || c.flow < out.flow ||
        (c.flow == out.flow && c.tree.delay < out.tree.delay)) {
      chosen = slot;
      out = c;
    }
  }
  return chosen;
}

// The walks visit the ANDs in level order (backwards for the reverse walks), so a tile
// waits only for lower levels.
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

__device__ Leaves trivial_cut(NodeId node) {
  Leaves cut{};
  if (node == 0) return cut;  // the constant: no leaves, false
  cut.size = 1;
  cut.truth = variable(0);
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
  cut.truth = (variable(0) ^ (low & 1u ? ~Word{0} : 0)) & (variable(1) ^ (high & 1u ? ~Word{0} : 0));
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

// The union of the leaves, if it has at most `limit`.
__device__ bool merge_leaves(const Leaves& a, const Leaves& b, unsigned limit, Leaves& out) {
  unsigned n = 0, i = 0, j = 0;
  while (i < a.size || j < b.size) {
    if (n == limit) return false;
    const NodeId x = i < a.size ? a.node[i] : ~0u, y = j < b.size ? b.node[j] : ~0u;
    const NodeId least = min(x, y);
    i += x == least;
    j += y == least;
    out.node[n++] = least;
  }
  for (unsigned k = n; k < kLeaves; ++k) out.node[k] = 0;
  out.size = n;
  out.truth = 0;
  return true;
}

// The table of `cut` read over the leaves of `out` (a superset of its leaves, both sorted).
__device__ Word expand(const Leaves& cut, const Leaves& out) {
  unsigned pos[kLeaves];
  for (unsigned k = 0, p = 0; k < cut.size; ++k) {
    while (out.node[p] != cut.node[k]) ++p;
    pos[k] = p;
  }
  Word x = cut.truth;
  // From the highest variable down: the place a variable moves to holds no variable yet.
  for (unsigned k = cut.size; k-- > 0;)
    if (pos[k] != k) x = swap_variables(x, k, pos[k]);
  return x;
}

// The function of the AND over the union merge_leaves left in `out`, without the leaves it
// does not read.
__device__ void merge_truth(const Leaves& a, const Leaves& b, Word invert_a, Word invert_b,
                            Leaves& out) {
  Word x = (expand(a, out) ^ invert_a) & (expand(b, out) ^ invert_b);
  unsigned kept = 0;
  for (unsigned k = 0; k < out.size; ++k) {
    if (!reads(x, k)) continue;
    if (kept != k) x = swap_variables(x, kept, k);
    out.node[kept++] = out.node[k];
  }
  out.truth = x;
  for (unsigned k = kept; k < kLeaves; ++k) out.node[k] = 0;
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

// A leaf set as a 64-bit mask of leaf ids modulo 64. Equal sets have equal masks, and a
// subset's mask is a submask, so most comparisons end here.
__device__ Word signature(const Leaves& cut) {
  Word mask = 0;
  for (unsigned i = 0; i < cut.size; ++i) mask |= Word{1} << (cut.node[i] & 63u);
  return mask;
}

struct Ranked {
  Leaves cut;
  Word mask;  // signature(cut)
  std::uint32_t delay;
  float flow;
};

__device__ bool earlier(const Ranked& a, const Ranked& b) {
  if (a.delay != b.delay) return a.delay < b.delay;
  if (a.flow != b.flow) return a.flow < b.flow;
  return a.cut.size < b.cut.size;
}

// Whether `cut` cannot rank before `last` whatever its cover, from bounds that hold for
// either polarity. Every leaf is read, so each is a leaf of the tree: the arrival is at least
// the Kraft time of the leaves, and the tree has at least size - 1 ANDs. The flow bound adds
// the leaves' flows in the order evaluate_cut does, and float addition is monotone, so it
// does not exceed the flow evaluate_cut finds.
__device__ bool cannot_rank(const Leaves& cut, const Ranked& last, const std::uint32_t* arrival,
                            const float* flows) {
  std::uint32_t times[kLeaves] = {};
  for (unsigned i = 0; i < cut.size; ++i) times[i] = arrival[cut.node[i]];
  const auto bound = cut.size ? kraft_time(times, cut.size) : 0u;
  if (bound != last.delay) return bound > last.delay;
  float flow = static_cast<float>(cut.size ? cut.size - 1 : 0);
  for (unsigned i = 0; i < cut.size; ++i) flow += flows[cut.node[i]];
  return flow > last.flow;
}

#ifdef AIG_DIAG
__device__ unsigned long long g_diag[8];  // pairs, merged, filtered, evaluated, step clk, eval clk, nodes, stored
#endif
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
#ifdef AIG_DIAG
    long long t_start = clock64(), t_eval = 0;
    unsigned long long n_pairs = 0, n_merged = 0, n_filtered = 0, n_eval = 0;
#endif
    Leaves lefts[2 + kStoredCuts];
    Word left_masks[2 + kStoredCuts];
    const auto left_count = fanin_cuts(s, left, lefts);
    for (unsigned i = 0; i < left_count; ++i) left_masks[i] = signature(lefts[i]);
    const auto plain = plain_cut(s, node);
    Ranked kept[kStoredCuts];
    unsigned count = 0;
    const auto right_count = right < s.g.first_and ? 1 : 2 + ((s.choice[right] >> 12) & 15u);
    for (unsigned j = 0; j < right_count; ++j) {
      const auto other = j == 0 ? trivial_cut(right) : j == 1 ? plain_cut(s, right)
                                                              : load_cut(s, right, j - 1);
      const auto other_mask = signature(other);
      for (unsigned i = 0; i < left_count; ++i) {
        Leaves cut;
#ifdef AIG_DIAG
        ++n_pairs;
#endif
        auto mask = left_masks[i] | other_mask;
        // Signature collisions only lower this bound on the union size.
        if (__popcll(mask) > s.limit) continue;
        if (!merge_leaves(lefts[i], other, s.limit, cut)) continue;
#ifdef AIG_DIAG
        ++n_merged;
#endif
        // A leaf set already kept (or the plain AND's) has this same function. The check
        // repeats after unread leaves are dropped.
        bool seen = same_leaves(cut, plain);
        for (unsigned k = 0; k < count && !seen; ++k)
          seen = kept[k].mask == mask && same_leaves(kept[k].cut, cut);
        if (seen) continue;
        const auto size = cut.size;
        merge_truth(lefts[i], other, l0 & 1u ? ~Word{0} : 0, l1 & 1u ? ~Word{0} : 0, cut);
        if (cut.size != size) {
          mask = signature(cut);
          seen = same_leaves(cut, plain);
          for (unsigned k = 0; k < count && !seen; ++k)
            seen = kept[k].mask == mask && same_leaves(kept[k].cut, cut);
          if (seen) continue;
        }
        // A cut whose leaves contain a kept cut's is dominated and dropped, and a cut drops
        // the kept cuts it dominates: dominated cuts would fill the slots with leaf sets
        // from one part of the cone.
        bool dominated = false;
        for (unsigned k = 0; k < count && !dominated; ++k)
          dominated = (kept[k].mask & ~mask) == 0 && dominates(kept[k].cut, cut);
        if (dominated) continue;
        unsigned drops = 0;
        for (unsigned k = 0; k < count; ++k)
          if ((mask & ~kept[k].mask) == 0 && dominates(cut, kept[k].cut)) drops |= 1u << k;
        // With every slot taken, a cut that cannot rank before the last kept one changes
        // nothing unless it dominates a kept cut (which it would drop): skip its covers.
        if (count == s.stored && !drops && cannot_rank(cut, kept[count - 1], s.arrival, s.flow))
          continue;
#ifdef AIG_DIAG
        ++n_filtered;
        const long long t_e = clock64();
#endif
        const auto c = evaluate_cut(cut, cached_shape(s.cache, cut.truth, cut.size), s.arrival, s.flow);
#ifdef AIG_DIAG
        t_eval += clock64() - t_e;
        ++n_eval;
#endif
        if (c.tree.delay == kUnset) continue;
        const Ranked ranked{cut, mask, c.tree.delay, c.flow};
        if (drops) {
          unsigned remaining = 0;
          for (unsigned k = 0; k < count; ++k) {
            if (!((drops >> k) & 1u)) kept[remaining++] = kept[k];
          }
          count = remaining;
        }
        unsigned at = count;
        if (count == s.stored) {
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
    // The kept cuts are sorted by delay, then flow. Ties keep the plain AND.
    const bool use_cut = count && (kept[0].delay < own.tree.delay ||
                                   (kept[0].delay == own.tree.delay && kept[0].flow < own.flow));
    const auto delay = use_cut ? kept[0].delay : own.tree.delay;
    const unsigned best_slot = use_cut ? 1 : 0;
    float least = own.flow;
    for (unsigned k = 0; k < count; ++k) least = min(least, kept[k].flow);
    s.flow[node] = per_use(s, node, least);
    s.choice[node] = best_slot | (count << 12);
#ifdef AIG_DIAG
    atomicAdd(&g_diag[0], n_pairs); atomicAdd(&g_diag[1], n_merged);
    atomicAdd(&g_diag[2], n_filtered); atomicAdd(&g_diag[3], n_eval);
    atomicAdd(&g_diag[4], (unsigned long long)(clock64() - t_start));
    atomicAdd(&g_diag[5], (unsigned long long)t_eval);
    atomicAdd(&g_diag[6], 1ull); atomicAdd(&g_diag[7], (unsigned long long)count);
#endif
    DeviceAtomic(s.arrival[node]).store(delay, cuda::memory_order_release);
    return true;
  }
};

// ---- the same walk with one tile of L lanes per node ---------------------------------
// The lanes take the fanin cut pairs L at a time: each merges one pair and finds its covers
// unless the kept cuts already rule it out. The tile then takes the pairs in the walk's
// order. Lane k holds kept cut k in registers, so a check of a pair against the kept cuts is
// one vote and an insertion is one shuffle. A pair ruled out by kept cuts that have since
// changed gets its covers then.

struct PairSlot {
  Leaves pre;  // leaf set before unread leaves are dropped
  Leaves cut;
  Word pre_mask, cut_mask;
  std::uint32_t delay;
  float flow;
  bool evaluated;  // delay and flow are set
};

struct Held {
  Leaves cut;
  Word mask;
  std::uint32_t delay;
  float flow;
};

template <class T, class Tile>
__device__ T shuffle(const Tile& tile, const T& value, unsigned lane) {
  static_assert(sizeof(T) % sizeof(std::uint32_t) == 0);
  std::uint32_t words[sizeof(T) / sizeof(std::uint32_t)];
  memcpy(words, &value, sizeof(T));
  for (auto& w : words) w = tile.shfl(w, lane);
  T out;
  memcpy(&out, words, sizeof(T));
  return out;
}

__device__ bool ranks_before(std::uint32_t delay, float flow, unsigned size, const Held& b) {
  if (delay != b.delay) return delay < b.delay;
  if (flow != b.flow) return flow < b.flow;
  return size < b.cut.size;
}

template <unsigned L>
__global__ void fastest_group(State s) {
  static_assert(L > kStoredCuts, "a lane per kept cut and one more");
  namespace cg = cooperative_groups;
  auto tile = cg::tiled_partition<L>(cg::this_thread_block());
  const unsigned rank = tile.thread_rank();
  __shared__ PairSlot scratch[kBlockSize];
  PairSlot* pairs = scratch + (threadIdx.x / L) * L;
  PairSlot& mine = pairs[rank];
  const NodeId nodes = s.g.node_count - s.g.first_and;
  for (;;) {
    NodeId position = 0;
    if (rank == 0) position = atomicAdd(&s.counters->tiles[0], 1u);
    position = tile.shfl(position, 0);
    if (position >= nodes) return;
    const NodeId node = s.order[position];
    const Lit l0 = s.g.fanin0[node], l1 = s.g.fanin1[node];
    const NodeId left = l0 >> 1, right = l1 >> 1;
    // Each lane acquires. The release that publishes a fanin also publishes its cuts,
    // and only the lane that acquired is guaranteed to see those writes.
    for (;;) {
      const bool ready =
          DeviceAtomic(s.arrival[left]).load(cuda::memory_order_acquire) != kUnset &&
          DeviceAtomic(s.arrival[right]).load(cuda::memory_order_acquire) != kUnset;
      if (tile.all(ready)) break;
    }
    const unsigned left_count = left < s.g.first_and ? 1 : 2 + ((s.choice[left] >> 12) & 15u);
    const unsigned right_count = right < s.g.first_and ? 1 : 2 + ((s.choice[right] >> 12) & 15u);
    const auto plain = plain_cut(s, node);
    const unsigned total = left_count * right_count;
    unsigned count = 0;  // kept cuts, the same in every lane
    Held held;           // kept cut `rank`, for rank < count
    for (unsigned start = 0; start < total; start += L) {
      // ---- one pair per lane
      const unsigned p = start + rank;
      bool valid = false;
      Leaves pre, cut;
      Word pre_mask = 0, cut_mask = 0;
      if (p < total) {
        const unsigned i = p % left_count, j = p / left_count;
        const auto a = i == 0 ? trivial_cut(left) : i == 1 ? plain_cut(s, left) : load_cut(s, left, i - 1);
        const auto b = j == 0 ? trivial_cut(right) : j == 1 ? plain_cut(s, right) : load_cut(s, right, j - 1);
        valid = merge_leaves(a, b, s.limit, cut);
        if (valid) {
          pre = cut;
          merge_truth(a, b, l0 & 1u ? ~Word{0} : 0, l1 & 1u ? ~Word{0} : 0, cut);
          pre_mask = signature(pre);
          cut_mask = cut.size == pre.size ? pre_mask : signature(cut);
        }
      }
      // The scan's checks against the kept cuts so far; the scan repeats them.
      bool skip = !valid;
      bool pre_plain = false, cut_plain = false;
      if (valid) {
        pre_plain = same_leaves(pre, plain);
        cut_plain = same_leaves(cut, plain);
        skip = pre_plain || (cut.size != pre.size && cut_plain);
      }
      bool drops = false;
      for (unsigned k = 0; k < count; ++k) {
        const Leaves other = shuffle(tile, held.cut, k);
        const Word other_mask = tile.shfl(held.mask, k);
        if (skip) continue;
        skip = (other_mask == pre_mask && same_leaves(other, pre)) ||
               (cut.size != pre.size && other_mask == cut_mask && same_leaves(other, cut)) ||
               ((other_mask & ~cut_mask) == 0 && dominates(other, cut));
        drops = drops || ((cut_mask & ~other_mask) == 0 && dominates(cut, other));
      }
      if (count == s.stored) {
        const auto last_delay = tile.shfl(held.delay, count - 1);
        const auto last_flow = tile.shfl(held.flow, count - 1);
        if (!skip && !drops) {
          Ranked last;
          last.delay = last_delay;
          last.flow = last_flow;
          skip = cannot_rank(cut, last, s.arrival, s.flow);
        }
      }
      mine.evaluated = false;
      if (valid) {
        mine.pre = pre;
        mine.cut = cut;
        mine.pre_mask = pre_mask;
        mine.cut_mask = cut_mask;
        if (!skip) {
          const auto c = evaluate_cut(cut, cached_shape(s.cache, cut.truth, cut.size), s.arrival, s.flow);
          mine.delay = c.tree.delay;
          mine.flow = c.flow;
          mine.evaluated = true;
        }
      }
      // Visit only viable lanes, in the same order. A skipped evaluation may
      // still be needed if an earlier pair has displaced a kept cut.
      unsigned live = tile.ballot(valid && !pre_plain && !cut_plain &&
                                  (!mine.evaluated || mine.delay != kUnset));
      tile.sync();
      for (; live; live &= live - 1) {
        const unsigned q = __ffs(live) - 1;
        const PairSlot& slot = pairs[q];
        const bool in = rank < count;
        const Word slot_pre_mask = slot.pre_mask, slot_cut_mask = slot.cut_mask;
        const unsigned slot_pre_size = slot.pre.size, slot_cut_size = slot.cut.size;
        if (tile.any(in && held.mask == slot_pre_mask && same_leaves(held.cut, slot.pre)))
          continue;
        if (slot_cut_size != slot_pre_size &&
            tile.any(in && held.mask == slot_cut_mask && same_leaves(held.cut, slot.cut)))
          continue;
        if (tile.any(in && (held.mask & ~slot_cut_mask) == 0 && dominates(held.cut, slot.cut)))
          continue;
        const unsigned dropped =
            tile.ballot(in && (slot_cut_mask & ~held.mask) == 0 && dominates(slot.cut, held.cut));
        if (!slot.evaluated) {
          if (count == s.stored && !dropped) {
            Ranked last;
            last.delay = tile.shfl(held.delay, count - 1);
            last.flow = tile.shfl(held.flow, count - 1);
            if (cannot_rank(slot.cut, last, s.arrival, s.flow)) continue;
          }
          if (rank == q) {
            const auto c = evaluate_cut(slot.cut, cached_shape(s.cache, slot.cut.truth, slot.cut.size),
                                        s.arrival, s.flow);
            mine.delay = c.tree.delay;
            mine.flow = c.flow;
          }
          tile.sync();
        }
        const std::uint32_t delay = slot.delay;
        if (delay == kUnset) continue;
        const float flow = slot.flow;
        if (dropped) {
          // Drop the kept cuts the pair dominates, keeping the order of the rest.
          const unsigned staying = ~dropped & ((1u << count) - 1u);
          const unsigned from = __fns(staying, 0, rank + 1);
          const auto moved = shuffle(tile, held, from < L ? from : 0);
          if (rank < static_cast<unsigned>(__popc(staying))) held = moved;
          count = __popc(staying);
        }
        // Count the prefix that stays ahead, including ties.
        const unsigned at =
            __popc(tile.ballot(rank < count && !ranks_before(delay, flow, slot_cut_size, held)));
        if (at == s.stored) continue;
        const unsigned last = min(count, s.stored - 1);
        count = last + 1;
        const auto up = shuffle(tile, held, rank ? rank - 1 : 0);
        if (rank > at && rank <= last) {
          held = up;
        } else if (rank == at) {
          held.cut = slot.cut;
          held.mask = slot_cut_mask;
          held.delay = delay;
          held.flow = flow;
        }
      }
      tile.sync();
    }
    if (rank < count) store_cut(s, node, rank + 1, held.cut);
    // Lane zero already holds the earliest cut, breaking ties by flow.
    float least = rank < count ? held.flow : INFINITY;
    for (unsigned offset = L / 2; offset; offset /= 2)
      least = min(least, tile.shfl_down(least, offset));
    __threadfence();
    tile.sync();
    if (rank == 0) {
      const auto own = candidate(s, node, 0, s.arrival, s.flow);
      std::uint32_t delay = own.tree.delay;
      unsigned chosen = 0;
      if (count && (held.delay < delay || (held.delay == delay && held.flow < own.flow))) {
        delay = held.delay;
        chosen = 1;
      }
      s.flow[node] = per_use(s, node, count ? min(own.flow, least) : own.flow);
      s.choice[node] = chosen | (count << 12);
      DeviceAtomic(s.arrival[node]).store(delay, cuda::memory_order_release);
    }
    tile.sync();
  }
}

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
        if (chosen == kNoSlot) {
          chosen = s.choice[node] & 15u;
          c = candidate(s, node, chosen, s.arrival, s.flow);
        }
        with_depths(c, s.arrival);
        for (unsigned i = 0; i < c.cut.size; ++i)
          if (c.tree.depth[i] != kAbsent) require(s.required, s, c.cut.node[i], limit - c.tree.depth[i]);
        *cost += c.tree.area;
        *records += chosen != 0;
      }
    }
    const auto fast_limit = DeviceAtomic(s.fastest[node]).load(cuda::memory_order_relaxed);
    if (fast_limit != kFree) {
      auto c = candidate(s, node, s.choice[node] & 15u, s.arrival, s.flow);
      with_depths(c, s.arrival);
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
    auto chosen = candidate(s, node, 0, s.arrival2, s.flow);
    unsigned slot = 0;
    if (limit != kFree && chosen.tree.delay > limit) {
      Candidate c;
      slot = cheapest(s, node, limit, s.arrival2, s.flow, c);
      if (slot == kNoSlot) {
        // Nothing meets the time; the depth check of this cover rejects it.
        slot = 0;
        const auto count = slots(s, node);
        for (unsigned k = 1; k < count; ++k) {
          const auto other = candidate(s, node, k, s.arrival2, s.flow);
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
    } else if (limit != kFree) {
      // The plain AND meets the time. If one fanin is a single-reference AND, a stored
      // cut may still be a cheaper cone. Ties keep the plain AND.
      const bool single = (left >= s.g.first_and && s.fanout[left] == 1) ||
                          (right >= s.g.first_and && s.fanout[right] == 1);
      if (single) {
        const auto count = slots(s, node);
        for (unsigned k = 1; k < count; ++k) {
          const auto other = candidate(s, node, k, s.arrival2, s.flow);
          if (other.tree.delay == kUnset || other.tree.delay > limit) continue;
          if (other.flow < chosen.flow) {
            chosen = other;
            slot = k;
          }
        }
      }
    }
    s.flow[node] = per_use(s, node, chosen.flow);
    // Bits 16..23: the ANDs of the chosen cut, at most kMaxLocal.
    s.choice[node] |= slot << 8 | chosen.tree.area << 16;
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
      // The area was stored when the cut was chosen. Leaves of a stored cut are all read.
      if (slot == 0) {
        const NodeId fanins[2] = {s.g.fanin0[node] >> 1, s.g.fanin1[node] >> 1};
        for (const NodeId leaf : fanins)
          if (leaf >= s.g.first_and)
            DeviceAtomic(used[leaf]).store(1u, cuda::memory_order_relaxed);
      } else {
        const auto cut = load_cut(s, node, slot);
        for (unsigned i = 0; i < cut.size; ++i) {
          const auto leaf = cut.node[i];
          if (leaf >= s.g.first_and)
            DeviceAtomic(used[leaf]).store(1u, cuda::memory_order_relaxed);
        }
      }
      *cost += (s.choice[node] >> 16) & 0xffu;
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

// ---- small kernels ----------------------------------------------------------------------

__global__ void initialize(State s) {
  const NodeId node = thread_index();
  if (node >= s.g.node_count) return;
  const bool input = node < s.g.first_and;
  s.arrival[node] = s.arrival2[node] = input ? 0u : kUnset;
  s.flow[node] = 0.f;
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
  std::uint32_t times[kLeaves] = {};
  for (unsigned i = 0; i < cut.size; ++i) times[i] = arrival[cut.node[i]];
  const auto chosen = evaluate(cached_shape(s.cache, cut.truth, cut.size), cut.size, times);
  const auto index = atomicAdd(&s.counters->emitted, 1u);
  auto& record = records[index];
  Emitter emitter{record.ands, s.g.node_count, 0};
  const auto tree = sop_tree<true>(chosen.negated ? ~cut.truth : cut.truth, cut.size, times,
                                   cut.node, &emitter);
  record.match = {node, 1 - static_cast<std::int32_t>(emitter.count), tree.delay, slot, 0};
  record.output = tree.output ^ (chosen.negated ? 1u : 0u);
  record.and_count = emitter.count;
  winner_by_root[node] = index + 1;
  atomicAdd(&s.counters->new_ands, emitter.count);
}

// For `samples` random functions of six variables and arrival vectors: the tree the commit
// would build computes the function, has the ANDs and the arrival evaluate_time predicts,
// every leaf arrives at least its depth before the output, and the bounds of cannot_rank hold.
__global__ void check_trees(std::uint32_t count, std::uint32_t samples, std::uint32_t seed,
                            ShapeCache cache, unsigned long long* failures) {
  const auto index = thread_index();
  if (index >= count) return;
  auto state = (index * 0x9E3779B9u) ^ seed;
  const auto next = [&] { return state = state * 1664525u + 1013904223u; };
  for (std::uint32_t sample = 0; sample < samples; ++sample) {
    // A function of the first `vars` variables: random, or a sum of a few random cubes
    // (random tables rarely have a cover that small).
    const unsigned vars = 1 + (next() >> 8) % kLeaves;
    Word truth = 0;
    if ((next() >> 8) & 1u) {
      const Word high = next();
      const Word low = next();
      truth = (high << 32) | low;
    } else {
      const unsigned cubes = 1 + (next() >> 8) % 4;
      for (unsigned c = 0; c < cubes; ++c) {
        Word product = ~Word{0};
        for (unsigned v = 0; v < vars; ++v) {
          const auto r = (next() >> 8) % 3;
          if (r) product &= r == 1 ? variable(v) : ~variable(v);
        }
        truth |= product;
      }
    }
    // Make the table a function of `vars` variables only.
    for (unsigned v = vars; v < kLeaves; ++v)
      truth = (truth & ~variable(v)) | ((truth & ~variable(v)) << (1u << v));
    std::uint32_t arrival[kLeaves];
    for (auto& time : arrival) {
      const auto span = (next() >> 28) < 4 ? 40u : 4u;
      time = (next() >> 8) % span;
    }
    const NodeId leaves[kLeaves] = {1, 2, 3, 4, 5, 6};
    const auto shape = cached_shape(cache, truth, vars);
    const auto fast = evaluate_time(shape, vars, arrival);
    const auto stored = evaluate(shape, vars, arrival);
    const auto slow = evaluate(truth, vars, arrival);
    // Which polarity a non-candidate names does not matter.
    bool ok = fast.delay == slow.delay &&
              (fast.delay == kUnset || (fast.negated == slow.negated && fast.area == slow.area));
    // The bounds cannot_rank uses: the Kraft time of the leaves read, and one AND fewer
    // than their number.
    if (fast.delay != kUnset) {
      std::uint32_t read_times[kLeaves];
      unsigned read = 0;
      for (unsigned v = 0; v < vars; ++v)
        if (reads(truth, v)) read_times[read++] = arrival[v];
      ok &= (read ? kraft_time(read_times, read) : 0u) <= fast.delay;
      ok &= (read ? read - 1 : 0u) <= fast.area;
    }
    // The stored shape builds the same tree as the cover it was taken from.
    ok &= stored.delay == slow.delay;
    if (slow.delay != kUnset) {
      ok &= stored.negated == slow.negated && stored.area == slow.area;
      for (unsigned v = 0; v < kLeaves; ++v) ok &= stored.depth[v] == slow.depth[v];
    }
    if (ok && slow.delay != kUnset) {
      Lit ands[2 * kMaxLocal];
      Emitter emitter{ands, 7, 0};
      const auto tree = sop_tree<true>(slow.negated ? ~truth : truth, vars, arrival, leaves, &emitter);
      Word value[7 + kMaxLocal] = {0, variable(0), variable(1), variable(2), variable(3),
                                   variable(4), variable(5)};
      std::uint32_t level[7 + kMaxLocal] = {0, arrival[0], arrival[1], arrival[2], arrival[3],
                                            arrival[4], arrival[5]};
      const auto read = [&](Lit lit) { return value[lit >> 1] ^ (lit & 1u ? ~Word{0} : 0); };
      for (unsigned k = 0; k < emitter.count; ++k) {
        value[7 + k] = read(ands[2 * k]) & read(ands[2 * k + 1]);
        level[7 + k] = 1 + max(level[ands[2 * k] >> 1], level[ands[2 * k + 1] >> 1]);
      }
      const auto output = tree.output ^ (slow.negated ? 1u : 0u);
      ok = emitter.count == slow.area && read(output) == truth && level[output >> 1] == slow.delay;
      for (unsigned v = 0; v < vars; ++v)
        if (slow.depth[v] != kAbsent) ok &= arrival[v] + slow.depth[v] <= slow.delay;
    }
    if (!ok) atomicAdd(failures, 1ull);
  }
}

}  // namespace

Result<std::uint64_t> detail::check_sop_trees6(std::uint32_t samples, std::uint32_t seed) {
  constexpr std::uint32_t threads = 4096;
  WordBuffer buffer;
  // Force contention and exhaustion while comparing against uncached ISOP.
  constexpr std::size_t bytes = sizeof(unsigned long long) + kShapeProbes * sizeof(ShapeEntry);
  if (auto status = buffer.reserve(bytes / sizeof(std::uint32_t)); !status)
    return backend_error(status);
  auto* failures = reinterpret_cast<unsigned long long*>(buffer.data());
  if (auto status = check(cudaMemset(failures, 0, bytes), "clear tree check"); !status)
    return backend_error(status);
  const ShapeCache cache{reinterpret_cast<ShapeEntry*>(failures + 1), kShapeProbes - 1,
                         64u - std::countr_zero(kShapeProbes)};
  check_trees<<<blocks(threads), kBlockSize>>>(threads, samples, seed, cache, failures);
  if (auto status = check(cudaGetLastError(), "check_trees"); !status) return backend_error(status);
  std::uint64_t count = 0;
  if (auto status = copy_and_wait(&count, failures, sizeof(count), cudaMemcpyDeviceToHost, nullptr);
      !status) return backend_error(status);
  return count;
}

Status RewriteEngine::sop_balance_round_wide(DeviceAig& graph, const SopBalanceOptions& options,
                                             SopBalanceStats& stats, bool timed) {
  // The device arrays are fixed at kLeaves and kStoredCuts. The CLI clamps, but this is a
  // public entry: a larger leaf count or a cut count outside 2..16 indexes off those arrays.
  if (options.cuts < 2 || options.cuts > kStoredCuts + 1 || options.leaves > kLeaves)
    return std::unexpected("sopbalance: cuts 2 to 16, leaves up to 6");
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
  const std::size_t n = g.node_count;
  // A whole number of 16-byte vectors, so what follows the cuts stays aligned.
  const std::size_t cut_words =
      (std::size_t{ands} * (options.cuts - 1) * (options.leaves == 5 ? kCutWords5 : kCutWords) + 3) &
      ~std::size_t{3};
  // Budget one slot per cut, rounded up. Five-input cuts have fewer distinct
  // functions, so keep their previous 12 MiB ceiling.
  const auto max_slots = std::size_t{1} << (options.leaves == 5 ? 18 : kMaxShapeBits);
  const auto cache_slots = std::bit_ceil(
      std::clamp(std::size_t{ands} * options.cuts, std::size_t{kShapeProbes}, max_slots));
  const std::size_t cache_words = cache_slots * (sizeof(ShapeEntry) / sizeof(std::uint32_t));
  if (auto status = work.nodes.reserve_released(cut_words + cache_words + kCounterWords +
                                                kNodeArrays * n);
      !status) return status;
  // The cuts first, at the allocation's alignment, then the cache and the counters (both hold
  // 64-bit words; the cuts and the cache are whole multiples of them).
  auto* cuts = work.nodes.data();
  auto* cache = reinterpret_cast<ShapeEntry*>(work.nodes.data() + cut_words);
  auto* counters = reinterpret_cast<Counters*>(work.nodes.data() + cut_words + cache_words);
  auto* base = work.nodes.data() + cut_words + cache_words + kCounterWords;
  const State s{g,
                graph.and_by_level_,
                analysis_.view().fanout,
                cuts,
                base,
                reinterpret_cast<float*>(base + n),
                base + 2 * n,
                base + 3 * n,
                base + 4 * n,
                base + 5 * n,
                base + 6 * n,
                counters,
                options.leaves,
                options.cuts - 1,
                {cache, static_cast<std::uint32_t>(cache_slots - 1),
                 64u - std::countr_zero(cache_slots)}};
  const auto walkers = detail::scaled_tile_blocks(ands);
  int device = 0, processors = 0;
  if (auto status = detail::check(cudaGetDevice(&device), "cudaGetDevice"); !status) return status;
  if (auto status = detail::check(
          cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device),
          "cudaDeviceGetAttribute"); !status) return status;
  const auto walkers_heavy = 2u * static_cast<std::uint32_t>(processors);
  const auto po_blocks = std::max(1u, blocks(g.po_count));
  if (auto status = detail::check(cudaMemsetAsync(counters, 0, sizeof(Counters)), "clear counters");
      !status) return status;
  if (auto status = detail::check(cudaMemsetAsync(cache, 0, cache_slots * sizeof(ShapeEntry)),
                                  "clear shape cache");
      !status) return status;
  initialize<<<blocks(g.node_count), kBlockSize>>>(s);
#ifdef AIG_DIAG
  { unsigned long long z[8] = {}; cudaMemcpyToSymbol(g_diag, z, sizeof z); }
#endif
  // A tile of kGroup lanes per node, unless an average level alone has an AND for every
  // thread the one-thread-per-node walk keeps resident: then the walk fills the GPU and does
  // without the tile's votes. Measured on an RTX 4090 at -K 6, the tile is faster up to
  // about 18k ANDs a level (b19 37 ms against 122, leon3 56 against 67) and the walk beyond
  // (sixteen, 116k a level, 454 ms against 682).
  if (ands / std::max<std::uint64_t>(graph.depth(), 1) >= std::uint64_t{walkers_heavy} * kBlockSize) {
    fastest_walk<<<std::min(walkers_heavy, std::max(1u, blocks(ands))), kBlockSize>>>(s);
  } else {
    constexpr unsigned kGroup = 32;
    int per_sm = 1;
    if (auto status = detail::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                                        &per_sm, fastest_group<kGroup>, kBlockSize, 0),
                                    "sopbalance occupancy");
        !status)
      return status;
    const unsigned grid =
        static_cast<unsigned>(processors) * static_cast<unsigned>(std::max(per_sm, 1));
    fastest_group<kGroup><<<grid, kBlockSize>>>(s);
  }
  output_arrival<<<po_blocks, kBlockSize>>>(s, s.arrival, &counters->best_depth);
  if (auto status = launched("sopbalance fastest arrivals"); !status) return status;
  std::uint32_t best = 0;
  if (auto status = detail::copy_and_wait(&best, &counters->best_depth, sizeof(best),
                                          cudaMemcpyDeviceToHost, nullptr);
      !status) return status;
#ifdef AIG_DIAG
  { unsigned long long d[8]; cudaMemcpyFromSymbol(d, g_diag, sizeof d);
    std::fprintf(stderr, "DIAG nodes=%llu pairs=%llu merged=%llu filtered=%llu evaluated=%llu stored=%llu step_clk=%llu eval_clk=%llu\n",
                 d[6], d[0], d[1], d[2], d[3], d[7], d[4], d[5]); }
#endif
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

}  // namespace aig::gpu
