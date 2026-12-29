#include "gpu/evaluate.hpp"

#include <algorithm>
#include <chrono>
#include <memory>

#include "eval/factor.hpp"
#include "alap.cuh"
#include "choose.cuh"
#include "followup.cuh"
#include "hash.cuh"
#include "internal.cuh"
#include "selection.cuh"

namespace aig::gpu {
namespace {

constexpr std::uint32_t kMffcCap = 48;
static_assert(kMaxCutLeaves == 4);
// Most candidates fit the compact record. A batch with a longer list uses full records.
constexpr std::uint32_t kStoredOwn = 6;
constexpr std::uint32_t kStoredProt = 14;
constexpr std::uint32_t kMaxLocal = rwr::kMaxSubgraphNodes;
constexpr NodeId kNone = 0xffffffffu;

// GPU evaluation caps old IDs at 30 bits. The free slot bit tags
// a match carrying two old literals instead of a cut and subgraph index.
constexpr std::uint32_t kFactoredSlotBit = 1u << 31;
constexpr std::uint32_t kCascadeSlotBit = 1u << 30;
constexpr std::uint32_t kCascadeSlot = 254;
constexpr std::size_t kClassOffset = rwr::kNumTruths;
constexpr std::size_t kGraphOffset = kClassOffset + rwr::kNumClasses + 1;
constexpr std::uint32_t kXorClass = 180;  // 0x0ff0, canonical inputs 2 and 3.
constexpr std::uint8_t kXorA = 2 * (rwr::kSubgraphFirstInput + 2);
constexpr std::uint8_t kXorB = 2 * (rwr::kSubgraphFirstInput + 3);
constexpr std::uint8_t kXorAnd = 2 * rwr::kSubgraphFirstNode;
// This equivalent XOR form can reuse a&b or !a&!b already present in the AIG.
constexpr rwr::SubgraphNode kXorNodes[] = {
    {kXorA, kXorB}, {kXorA ^ 1u, kXorB ^ 1u}, {kXorAnd ^ 1u, (kXorAnd + 2u) ^ 1u}};
constexpr rwr::Subgraph kXorVariant{kXorNodes, kXorAnd + 4u};

// The resident table merges the ABC and CULS rewrite libraries.
#include "depth_library.inc"

template <bool Expanded>
struct LibraryView {
  const std::uint32_t* table;
  const std::uint32_t* nodes;

  __device__ std::uint32_t npn(std::uint32_t truth) const {
    const auto info = table[truth];
    return Expanded ? (info & 0x00ffff00u) | (info >> 24) : info;
  }

  __device__ const std::uint32_t* class_offsets() const {
    return Expanded ? kResidentDeviceGraphs : table + kClassOffset;
  }

  __device__ const std::uint32_t* edges() const {
    return Expanded ? kResidentDeviceGraphs + rwr::kNumClasses + 1 + kResidentGraphCount : nodes;
  }
};

Status upload_library(detail::WordBuffer& buffer, std::uint32_t& graph_count, cudaStream_t stream) {
  std::vector<std::uint32_t> table(kGraphOffset), edges;
  for (std::uint32_t i = 0; i < rwr::kNumTruths; ++i) {
    const auto [cls, perm, phase] = rwr::npn_lookup(static_cast<std::uint16_t>(i));
    // Keep ABC's original class and the complementary class used by the expanded library.
    const auto expanded = cls ? cls : rwr::npn_lookup(static_cast<std::uint16_t>(i ^ 0xffffu)).cls;
    // Store four two-bit leaf selectors directly in the permutation byte.
    const auto& p = rwr::permutation(perm);
    const std::uint32_t packed = p[0] | (p[1] << 2) | (p[2] << 4) | (p[3] << 6);
    table[i] = cls | (packed << 8) | (std::uint32_t{phase} << 16) |
               (std::uint32_t{expanded} << 24);
  }
  for (std::uint32_t cls = 0; cls < rwr::kNumClasses; ++cls) {
    table[kClassOffset + cls] = table.size() - kGraphOffset;
    const auto graphs = rwr::class_subgraphs(static_cast<std::uint8_t>(cls));
    for (std::size_t i = 0; i < graphs.size() + (cls == kXorClass); ++i) {
      const auto graph = i < graphs.size() ? graphs[i] : kXorVariant;
      if (edges.size() > 0xffffu) return std::unexpected("GPU subgraph table offset exceeds 16 bits");
      table.push_back(static_cast<std::uint32_t>(edges.size()) |
                      (static_cast<std::uint32_t>(graph.nodes.size()) << 16) |
                      (std::uint32_t{graph.root} << 24));
      for (const auto& node : graph.nodes) edges.push_back(node.lit0 | (node.lit1 << 8));
    }
  }
  const auto count = table.size() - kGraphOffset;
  table[kClassOffset + rwr::kNumClasses] = count;
  table.insert(table.end(), edges.begin(), edges.end());
  if (auto status = buffer.reserve(table.size()); !status) return status;
  if (auto status = detail::copy_and_wait(buffer.data(), table.data(),
          table.size() * sizeof(table[0]), cudaMemcpyHostToDevice, stream); !status) return status;
  graph_count = count;
  return {};
}

struct EvalCut {
  NodeId leaves[kMaxCutLeaves];
  std::uint32_t size;
  std::uint32_t info;
  std::uint32_t truth;
};

template <bool Expanded>
__device__ EvalCut load_cut(CutView cuts, LibraryView<Expanded> lib, NodeId root, std::uint32_t slot) {
  EvalCut cut{};
  const std::size_t plane = slot - 1;
  const auto index = plane * cuts.node_count + root;
  const auto meta = cuts.metadata[index];
  cut.truth = meta & 0xffffu;
  cut.size = (meta >> 26) & 7u;
  cut.info = lib.npn(cut.truth);
  for (std::uint32_t i = 0; i < cut.size; ++i) {
    cut.leaves[i] = cuts.leaves[(plane * kMaxCutLeaves + i) * cuts.node_count + root];
  }
  return cut;
}

__device__ bool has_node(const NodeId* ids, std::uint32_t count, NodeId id) {
  for (std::uint32_t i = 0; i < count; ++i) {
    if (ids[i] == id) return true;
  }
  return false;
}

// Track only the refcounts touched by this cut. Fanout-one gates can
// immediately enter own without using the pending dereference list.
__device__ std::uint32_t compute_mffc(AigView g, AnalysisView a, NodeId root,
                                      const EvalCut& cut, NodeId* own) {
  struct Pending {
    NodeId id;
    std::uint32_t refs;
  };
  // After processing i nodes, at least i - 1 incoming edges have been
  // spent admitting those nodes to own. Every distinct pending target
  // consumes another edge, even after its final reference is removed.
  Pending pending[kMffcCap + 1];
  std::uint32_t count = 1, pending_count = 0;
  own[0] = root;
  for (std::uint32_t i = 0; i < count; ++i) {
    const NodeId node = own[i];
    const NodeId fanins[] = {g.fanin0[node] >> 1, g.fanin1[node] >> 1};
    const std::uint32_t fanouts[] = {a.fanout[fanins[0]], a.fanout[fanins[1]]};
#pragma unroll
    for (unsigned k = 0; k < 2; ++k) {
      const auto f = fanins[k];
      if (f < g.first_and) continue;
      const auto refs = fanouts[k];
      // An AND cannot match the zero padding in a short cut.
      if ((refs > 2 * kMffcCap) | (cut.leaves[0] == f) | (cut.leaves[1] == f) |
          (cut.leaves[2] == f) | (cut.leaves[3] == f)) continue;
      if (refs != 1) {
        std::uint32_t at = 0;
        while (at < pending_count && pending[at].id != f) ++at;
        if (at == pending_count) {
          pending[pending_count++] = {f, refs - 1};
          continue;
        }
        if (--pending[at].refs != 0) continue;
      }
      if (count == kMffcCap) return 0;
      own[count++] = f;
    }
  }
  return count;
}

using detail::HashView;

using PackedCandidate = detail::SelectionCandidate<kMffcCap, kMaxCutLeaves + kMaxLocal>;
using SlimCandidate = detail::SelectionCandidate<kStoredOwn, kMaxCutLeaves + kMaxLocal>;

// Large graphs keep own and prot for every candidate, and build the replacement
// only for winners. `replacement` is only a match so the claim kernels still compile.
struct SparseClaim {
  static constexpr bool kDeferRecords = true;
  struct MatchOnly { Match match; } replacement;
  std::uint32_t own_count = 0, prot_count = 0;
  NodeId own[kStoredOwn]{};
  NodeId prot[kStoredProt]{};
};
static_assert(sizeof(PackedCandidate) % sizeof(std::uint32_t) == 0);

struct Trial {
  Lit output;
  std::int32_t cost;
  std::uint32_t level;
};

__device__ Lit leaf_output(const EvalCut& cut) {
  if (cut.size == 0) return cut.truth == 0xffffu;
  return (cut.leaves[0] << 1) | (cut.truth == 0x5555u);
}

template <bool Materialize, class Stored = PackedCandidate, bool Expanded>
__device__ Trial instantiate(AigView g, AnalysisView a, HashView hash, LibraryView<Expanded> lib,
                             const EvalCut& cut, NodeId root, const NodeId* own,
                             std::uint32_t own_count, std::uint32_t sub, std::int32_t budget,
                             Stored* out) {
  constexpr auto first = rwr::kSubgraphFirstNode;
  const auto perm = (cut.info >> 8) & 0xffu;
  const auto phase = cut.info >> 16;
  const auto* classes = lib.class_offsets();
  const auto rec = classes[rwr::kNumClasses + 1 + classes[cut.info & 0xffu] + sub];
  const auto* edges = lib.edges() + (rec & 0xffffu);
  const auto count = (rec >> 16) & 0xffu;
  Lit map[first + kMaxLocal];
  std::uint32_t levels[kMaxLocal];
  map[0] = 0;
#pragma unroll
  for (std::uint32_t i = 0; i < 4; ++i) {
    const auto s = (perm >> (2 * i)) & 3u;
    const auto leaf = s < 2 ? (s == 0 ? cut.leaves[0] : cut.leaves[1])
                            : (s == 2 ? cut.leaves[2] : cut.leaves[3]);
    map[1 + i] = (leaf << 1) ^ ((phase >> i) & 1u);
  }
  std::uint32_t local_count = 0;
  std::int32_t cost = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    const auto edge = edges[i];
    const Lit left = map[(edge & 0xffu) >> 1] ^ (edge & 1u);
    const Lit right = map[edge >> 9] ^ ((edge >> 8) & 1u);
    const Lit x = min(left, right), y = max(left, right);
    Lit formed;
    if (x == 0 || (x ^ 1u) == y) {
      formed = 0;
    } else if (x == 1 || x == y) {
      formed = y;
    } else {
      NodeId hit = (y >> 1) < g.node_count ? hash.find(x, y) : kNone;
      if (hit == root) return {kLitInvalid, cost, 0};
      // Shorter dependencies keep the expanded library from creating cyclic replacements.
      if (Expanded && hit != kNone && a.level[hit] >= a.level[root]) hit = kNone;
      if (hit != kNone) {
        // An old MFFC hit costs one AND but can still enable later lookups.
        if (has_node(own, own_count, hit)) {
          if (++cost > budget) return {kLitInvalid, cost, 0};
        } else if constexpr (Materialize) {
          out->prot[out->prot_count++] = hit;
        }
        formed = hit << 1;
      } else {
        if (++cost > budget) return {kLitInvalid, cost, 0};
        if constexpr (Materialize) {
          out->replacement.ands[2 * local_count] = x;
          out->replacement.ands[2 * local_count + 1] = y;
        } else {
          const auto xid = x >> 1, yid = y >> 1;
          const auto lx = xid < g.node_count ? a.level[xid] : levels[xid - g.node_count];
          const auto ly = yid < g.node_count ? a.level[yid] : levels[yid - g.node_count];
          levels[local_count] = 1 + max(lx, ly);
        }
        formed = (g.node_count + local_count++) << 1;
      }
    }
    map[first + i] = formed;
  }
  if constexpr (Materialize) out->replacement.and_count = local_count;
  const auto output_lit = rec >> 24;
  const auto output = map[output_lit >> 1] ^ (output_lit & 1u) ^ ((phase >> 4) & 1u);
  if constexpr (Materialize) {
    return {output, cost, 0};
  } else {
    const auto id = output >> 1;
    return {output, cost, id < g.node_count ? a.level[id] : levels[id - g.node_count]};
  }
}

// One warp owns one root. Lane c of the first phase filters cut c and counts its MFFC; the
// second phase deals the (cut, subgraph) trials of all cuts out to the lanes. The winner is
// the lexicographic best (gain, level) with the same tie rule as scanning the trials in order.
constexpr std::uint32_t kEvalWarps = detail::kBlockSize / 32;
static_assert(kMaxCutsPerNode <= 32);

struct WarpCut {
  EvalCut cut;
  std::uint32_t nown, first;
  NodeId own[kMffcCap];
};

struct Best {
  std::int32_t gain;
  std::uint32_t level, slot, sub, index;
};

__device__ bool better(const Best& x, const Best& y, bool prefer_later) {
  if (x.gain != y.gain) return x.gain > y.gain;
  if (x.level != y.level) return x.level < y.level;
  return prefer_later ? x.index > y.index : x.index < y.index;
}

struct MuxStage {
  Lit select, take, hold;
  NodeId root, on, off;
};

__device__ bool mux_stage(AigView g, Lit value, Lit hold, MuxStage& stage) {
  const NodeId root = value >> 1;
  if (root < g.first_and) return false;
  // The OR of the two product arms is represented by a complemented AND.
  const Lit a = g.fanin0[root], b = g.fanin1[root];
  if (!(a & b & 1u) || (a >> 1) < g.first_and || (b >> 1) < g.first_and) return false;
  const NodeId arms[] = {a >> 1, b >> 1};
  const Lit edges[][2] = {{g.fanin0[arms[0]], g.fanin1[arms[0]]},
                          {g.fanin0[arms[1]], g.fanin1[arms[1]]}};
  const Lit phase = (value & 1u) ^ 1u;
  for (unsigned i = 0; i < 4; ++i) {
    const auto on = i >> 1, off = on ^ 1u;
    const Lit select = edges[on][i & 1u];
    if ((select ^ 1u) != edges[off][0] && (select ^ 1u) != edges[off][1]) continue;
    const Lit fallback = edges[off][(select ^ 1u) == edges[off][0]] ^ phase;
    if (hold != kLitInvalid && hold != fallback) continue;
    stage = {select, edges[on][(i & 1u) ^ 1u] ^ phase, fallback,
             root, arms[on], arms[off]};
    return true;
  }
  return false;
}

constexpr unsigned kMaxMuxStages = 8;
constexpr unsigned kMinMuxStages = 3;
static_assert(kMaxMuxStages + 2 <= kMaxLocal && kMaxMuxStages + 2 <= kStoredProt);
static_assert(3 * kMaxMuxStages <= kMffcCap);

struct Cascade {
  MuxStage outer;
  unsigned count, own_count;
  std::uint32_t level;
};

__device__ bool find_cascade(AigView g, AnalysisView a, NodeId root, Cascade& out) {
  auto& outer = out.outer;
  if (!mux_stage(g, (root << 1) | 1u, kLitInvalid, outer))
    return false;
  for (unsigned i = 0; i < 2; ++i) {
    auto inner = outer;
    unsigned count = 1;
    unsigned own = 1 + (a.fanout[outer.on] == 1) + (a.fanout[outer.off] == 1);
    auto control = a.level[outer.select >> 1];
    // Every traversed multiplexer and the arm leading to it must be removable.
    for (; count < kMaxMuxStages; ++count) {
      MuxStage next;
      if (a.fanout[inner.on] != 1 || a.fanout[inner.take >> 1] != 1 ||
          !mux_stage(g, inner.take, outer.hold, next)) break;
      own += 1 + (a.fanout[next.on] == 1) + (a.fanout[next.off] == 1);
      control = max(control, a.level[next.select >> 1]);
      inner = next;
    }
    if (count >= kMinMuxStages) {
      out.count = count;
      out.own_count = own;
      // The longest path through the sorted selector chain uses count - 1 ANDs.
      out.level = 2 + max(control + count - 1,
                          max(a.level[inner.take >> 1], a.level[inner.hold >> 1]));
      return true;
    }
    outer.select ^= 1u;
    auto temp = outer.take;
    outer.take = outer.hold;
    outer.hold = temp;
    temp = outer.on;
    outer.on = outer.off;
    outer.off = temp;
  }
  return false;
}

// A cut or mux cascade stores gain in the slot word. Product factoring
// stores both old literals because its gain is fixed.
struct StoredMatch {
  NodeId root;
  std::uint32_t level, slot_and_gain, sub;
  static constexpr auto kSlotBits = 3u;
  static constexpr auto kSlotMask = (1u << kSlotBits) - 1;
  static_assert(kMaxCutsPerNode <= kSlotMask + 1);
  static_assert(kMffcCap < (kCascadeSlotBit >> kSlotBits));

  __device__ explicit StoredMatch(Match match)
      : root(match.root), level(match.level),
        slot_and_gain((match.slot & kFactoredSlotBit) ? match.slot
                         : (match.slot == kCascadeSlot ? kCascadeSlotBit : match.slot) |
                             (static_cast<std::uint32_t>(match.gain) << kSlotBits)),
        sub(match.sub) {}

  __device__ Match unpack() const {
    if (slot_and_gain & kFactoredSlotBit)
      return {root, kProductFactoringGain, level, slot_and_gain, sub};
    return {root, static_cast<std::int32_t>((slot_and_gain & ~kCascadeSlotBit) >> kSlotBits),
            level, slot_and_gain & kCascadeSlotBit ? kCascadeSlot : slot_and_gain & kSlotMask, sub};
  }
};

// One selected cut: four leaf ids plus the truth table and the leaf count.
// info is looked up from the library, and the other six stored cuts are not read.
struct WinnerCut {
  NodeId leaves[kMaxCutLeaves];
  std::uint32_t meta;
};

// With Recycle the roots come from `nodes` (or are root_base + i when there is no list) and
// the cuts are packed; a null `place` means the cut table follows the list. Follow marks a follow-up round: the graph has no
// reverse levels, and a candidate may not be deeper than its root.
template <bool Expanded, bool Recycle, bool Follow>
__device__ void evaluate_root(AigView g, AnalysisView a, CutView cuts, HashView hash,
                              LibraryView<Expanded> lib, std::uint32_t max_depth,
                              std::int32_t min_gain, bool prefer_later_ties,
                              std::uint32_t capacity, std::uint32_t* count,
                              StoredMatch* matches, const std::uint8_t* active,
                              const NodeId* nodes, const NodeId* place, unsigned width,
                              WinnerCut* saved_cuts, std::uint8_t* found, std::uint32_t i,
                              WarpCut* const wc, NodeId root_base) {
  constexpr unsigned kAll = 0xffffffffu;
  const auto depth = *a.depth;
  if (depth > max_depth) return;
  const auto lane = threadIdx.x & 31u;
  if (i >= (Recycle ? width : g.node_count - g.first_and)) return;
  const auto root = Recycle ? (nodes ? nodes[i] : root_base + i) : g.first_and + i;
  if ((active && !active[root]) || a.fanout[root] == 0) return;
  const std::uint64_t limit = std::uint64_t{max_depth} + 1;
  const auto root_level = a.level[root];
  const auto root_above = Follow ? 0u : a.rev_level[root];
  const auto physical = !Recycle ? root : place ? place[root] : i;
  const std::uint32_t ncuts = cuts.count[physical];
  // Whether a replacement of this level fits the depth rule of the round.
  const auto fits = [&](std::uint32_t level) {
    if constexpr (Follow) return level <= root_level;
    return std::uint64_t{level} + root_above <= limit;
  };
  const auto shortens = [&](std::uint32_t level) {
    if constexpr (Follow) return true;
    return level <= root_level ||
           std::uint64_t{level} + root_above <= std::uint64_t{depth} + 1;
  };

  std::uint32_t trials = 0;
  if (lane >= 1 && lane < ncuts) {
    WarpCut& w = wc[lane];
    if constexpr (Recycle) {
      const auto packed = reinterpret_cast<const detail::PackedCut*>(cuts.leaves)[
          std::size_t{physical} * (kMaxCutsPerNode - 1) + lane - 1];
      const auto truth = packed.meta & 0xffffu;
      w.cut = {{packed.leaves[0], packed.leaves[1], packed.leaves[2], packed.leaves[3]},
               min((packed.meta >> 26) & 7u, kMaxCutLeaves), lib.npn(truth), truth};
    } else {
      w.cut = load_cut(cuts, lib, root, lane);
    }
    const auto& cut = w.cut;
    const auto cls = cut.info & 0xffu;
    const auto* classes = lib.class_offsets();
    const auto subs = classes[cls + 1] - classes[cls];
    bool skip = (cut.size >= 2 && subs == 0) ||
                (cut.size == 0 && cut.truth != 0 && cut.truth != 0xffffu) ||
                (cut.size == 1 && cut.truth != 0xaaaau && cut.truth != 0x5555u);
    if (!skip && cut.size > 2) {
      const auto ones = (a.fanout[cut.leaves[0]] == 1) + (a.fanout[cut.leaves[1]] == 1) +
                        (a.fanout[cut.leaves[2]] == 1) +
                        (cut.size == 4 && a.fanout[cut.leaves[3]] == 1);
      skip = ones > 2;
    }
    if (!skip) {
      w.nown = compute_mffc(g, a, root, cut, w.own);
      if (w.nown != 0 && static_cast<std::int32_t>(w.nown) >= min_gain)
        trials = cut.size < 2 ? 1u : subs;
    }
  }
  std::uint32_t inclusive = trials;
  for (unsigned d = 1; d < 32; d <<= 1) {
    const auto v = __shfl_up_sync(kAll, inclusive, d);
    if (lane >= d) inclusive += v;
  }
  const auto total = __shfl_sync(kAll, inclusive, 31);
  if (lane < ncuts) wc[lane].first = inclusive - trials;
  __syncwarp(kAll);

  Best mine{min_gain, 0xffffffffu, 0, 0, 0};
  std::int32_t warp_gain = min_gain;
  for (std::uint32_t base = 0; base < total; base += 32) {
    const auto t = base + lane;
    if (t < total) {
      std::uint32_t c = 1;
      while (c + 1 < ncuts && wc[c + 1].first <= t) ++c;
      const auto& w = wc[c];
      const auto sub = t - w.first;
      const EvalCut cut = w.cut;
      const Trial trial = cut.size < 2
          ? Trial{leaf_output(cut), 0, a.level[leaf_output(cut) >> 1]}
          : instantiate<false, PackedCandidate>(g, a, hash, lib, cut, root, w.own, w.nown, sub,
                               static_cast<std::int32_t>(w.nown) - warp_gain, nullptr);
      if (trial.output != kLitInvalid && fits(trial.level)) {
        const auto gain = static_cast<std::int32_t>(w.nown) - trial.cost;
        if (gain != 0 || shortens(trial.level)) {
          const Best cand{gain, trial.level, c, sub, t};
          if (better(cand, mine, prefer_later_ties)) mine = cand;
        }
      }
    }
    warp_gain = __reduce_max_sync(kAll, mine.gain);
  }
  // warp_gain already holds the maximum. Reduce the remaining tie keys in
  // order. Trial t belongs to lane t % 32, so only its slot and sub need
  // shuffling. With no valid trial all lanes keep the initial level and index.
  const auto best_level = __reduce_min_sync(kAll, mine.gain == warp_gain ? mine.level : ~0u);
  const bool tied = mine.gain == warp_gain && mine.level == best_level;
  const auto key = prefer_later_ties ? ~mine.index : mine.index;
  const auto best_key = __reduce_min_sync(kAll, tied ? key : ~0u);
  const auto from = (prefer_later_ties ? ~best_key : best_key) & 31u;
  const auto slot = __shfl_sync(kAll, mine.slot, from);
  const auto sub = __shfl_sync(kAll, mine.sub, from);
  if (lane != 0) return;
  Match best{root, warp_gain, best_level, slot, sub};
  ProductFactoring factor;
  if (min_gain == 0 && best.gain <= kProductFactoringGain &&
      find_product_factoring(g.fanin0, g.fanin1, a.fanout, g.first_and, root,
          [&](Lit x, Lit y) { return hash.find(x, y); }, factor)) {
    const auto level = 1 + max(a.level[factor.common >> 1], a.level[factor.alternatives >> 1]);
    if (fits(level) && (best.gain < kProductFactoringGain || level < best.level)) {
      best = {root, kProductFactoringGain, level,
              kFactoredSlotBit | factor.common, factor.alternatives};
    }
  }
  if (root_level >= 2 * kMinMuxStages &&
      best.gain <= 2 * static_cast<std::int32_t>(kMaxMuxStages - 1)) {
    Cascade cascade;
    if (find_cascade(g, a, root, cascade) && cascade.own_count >= cascade.count + 2) {
      const auto gain = static_cast<std::int32_t>(cascade.own_count - cascade.count - 2);
      if ((gain > best.gain || (gain == best.gain && cascade.level < best.level)) &&
          fits(cascade.level) && (gain || shortens(cascade.level)))
        best = {root, gain, cascade.level, kCascadeSlot, 0};
    }
  }
  if (best.level != 0xffffffffu) {
    const auto index = atomicAdd(count, 1u);
    if (found && best.gain > 0) found[root] = 1;
    if (index < capacity) {
      matches[index] = StoredMatch(best);
      if constexpr (Recycle) {
        if (best.slot < kMaxCutsPerNode) {
          const auto& cut = wc[best.slot].cut;
          saved_cuts[index] = {{cut.leaves[0], cut.leaves[1], cut.leaves[2], cut.leaves[3]},
                               cut.truth | (cut.size << 16)};
        }
      }
    }
  }
}

// One warp per root. With `listed`, the warps stride over a root count the device holds.
template <bool Expanded, bool Recycle = false, bool Follow = false>
__global__ void evaluate_roots(AigView g, AnalysisView a, CutView cuts, HashView hash,
                               LibraryView<Expanded> lib, std::uint32_t max_depth, std::int32_t min_gain,
                               bool prefer_later_ties,
                               std::uint32_t capacity, std::uint32_t* count,
                               StoredMatch* matches, const std::uint8_t* active,
                               const NodeId* nodes = nullptr, const NodeId* place = nullptr,
                               unsigned width = 0, WinnerCut* saved_cuts = nullptr,
                               std::uint8_t* found = nullptr,
                               const std::uint32_t* listed = nullptr, NodeId root_base = 0) {
  __shared__ WarpCut shared_cuts[kEvalWarps][kMaxCutsPerNode];
  const auto warp = threadIdx.x >> 5;
  const auto first = blockIdx.x * kEvalWarps + warp;
  if (!listed) {
    evaluate_root<Expanded, Recycle, Follow>(g, a, cuts, hash, lib, max_depth, min_gain,
        prefer_later_ties, capacity, count, matches, active, nodes, place, width, saved_cuts,
        found, first, shared_cuts[warp], root_base);
    return;
  }
  const auto roots = *listed;
  for (auto i = first; i < roots; i += gridDim.x * kEvalWarps) {
    evaluate_root<Expanded, Recycle, Follow>(g, a, cuts, hash, lib, max_depth, min_gain,
        prefer_later_ties, capacity, count, matches, active, nodes, place, roots, saved_cuts,
        found, i, shared_cuts[warp], root_base);
    // The next root reuses this warp's shared cuts.
    __syncwarp();
  }
}

template <class Stored, bool Expanded>
__device__ void materialize_one(AigView g, AnalysisView a, CutView cuts, HashView hash,
                                LibraryView<Expanded> lib, Match best, Stored& out,
                                const EvalCut* prepared = nullptr) {
  out.replacement = {.match = best, .output = 0, .and_count = 0, .ands = {}};
  if (best.slot & kFactoredSlotBit) {
    const Lit common = best.slot & ~kFactoredSlotBit;
    const Lit alternatives = best.sub;
    out.replacement.match.slot = kProductFactoringSlot;
    out.replacement.match.sub = 0;
    out.own_count = 3;
    out.own[0] = best.root;
    out.own[1] = g.fanin0[best.root] >> 1;
    out.own[2] = g.fanin1[best.root] >> 1;
    out.prot_count = 2;
    out.prot[0] = common >> 1;
    out.prot[1] = alternatives >> 1;
    out.replacement.and_count = 1;
    out.replacement.ands[0] = common;
    out.replacement.ands[1] = alternatives;
    out.replacement.output = (g.node_count << 1) | 1u;
    return;
  }
  if (best.slot == kCascadeSlot) {
    Cascade cascade;
    if (!find_cascade(g, a, best.root, cascade) ||
        cascade.own_count > std::extent_v<decltype(Stored::own)>) {
      out.replacement.match.gain = -0x7fffffff;
      return;
    }
    auto stage = cascade.outer;
    out.own_count = 0;
    out.prot_count = 0;
    // The same signed-literal order gives independent roots identical prefixes.
    Lit controls[kMaxMuxStages];
    for (unsigned j = 0; j < cascade.count; ++j) {
      out.own[out.own_count++] = stage.root;
      if (a.fanout[stage.on] == 1) out.own[out.own_count++] = stage.on;
      if (a.fanout[stage.off] == 1) out.own[out.own_count++] = stage.off;
      out.prot[out.prot_count++] = stage.select >> 1;
      unsigned k = j;
      while (k && stage.select < controls[k - 1]) {
        controls[k] = controls[k - 1];
        --k;
      }
      controls[k] = stage.select;
      if (j + 1 < cascade.count && !mux_stage(g, stage.take, stage.hold, stage)) {
        out.replacement.match.gain = -0x7fffffff;
        return;
      }
    }
    out.prot[out.prot_count++] = stage.take >> 1;
    out.prot[out.prot_count++] = stage.hold >> 1;
    auto* ands = out.replacement.ands;
    unsigned count = 0;
    const auto add = [&](Lit x, Lit y) {
      ands[2 * count] = x;
      ands[2 * count + 1] = y;
      return (g.node_count + count++) << 1;
    };
    Lit select = controls[0];
    for (unsigned j = 1; j < cascade.count; ++j) select = add(select, controls[j]);
    const Lit on = add(select, stage.take);
    const Lit off = add(select ^ 1u, stage.hold);
    out.replacement.output = add(on ^ 1u, off ^ 1u);
    out.replacement.and_count = count;
    return;
  }
  const auto cut = prepared ? *prepared : load_cut(cuts, lib, best.root, best.slot);
  NodeId own_nodes[kMffcCap];
  const auto nown = compute_mffc(g, a, best.root, cut, own_nodes);
  if (nown > std::extent_v<decltype(Stored::own)>) {
    out.own_count = 0;
    out.prot_count = 0;
    out.replacement.match.gain = -0x7fffffff;
    return;
  }
  out.own_count = nown;
  for (std::uint32_t k = 0; k < nown; ++k) out.own[k] = own_nodes[k];
  out.prot_count = cut.size;
  for (std::uint32_t k = 0; k < cut.size; ++k) out.prot[k] = cut.leaves[k];
  out.replacement.output = cut.size < 2 ? leaf_output(cut) :
      instantiate<true, Stored>(g, a, hash, lib, cut, best.root, out.own, out.own_count, best.sub,
                        kMaxLocal, &out).output;
}

template <bool Expanded>
__device__ EvalCut restore_cut(const WinnerCut& packed, LibraryView<Expanded> lib) {
  const auto truth = packed.meta & 0xffffu;
  return {{packed.leaves[0], packed.leaves[1], packed.leaves[2], packed.leaves[3]},
          min(packed.meta >> 16, kMaxCutLeaves), lib.npn(truth), truth};
}

template <class Stored, bool Expanded>
__device__ void materialize_match(AigView g, AnalysisView a, CutView cuts, HashView hash,
                                  LibraryView<Expanded> lib, Match match, Stored& out,
                                  const WinnerCut* saved_cuts, unsigned i) {
  if (saved_cuts && match.slot < kMaxCutsPerNode) {
    const auto cut = restore_cut(saved_cuts[i], lib);
    materialize_one(g, a, cuts, hash, lib, match, out, &cut);
  } else {
    materialize_one(g, a, cuts, hash, lib, match, out);
  }
}

template <class Stored, bool Expanded>
__global__ void materialize(AigView g, AnalysisView a, CutView cuts, HashView hash, LibraryView<Expanded> lib,
                            const StoredMatch* matches, const std::uint32_t* count, Stored* result,
                            const WinnerCut* saved_cuts) {
  const auto end = *count;
  for (auto i = detail::thread_index(); i < end; i += gridDim.x * blockDim.x)
    materialize_match(g, a, cuts, hash, lib, matches[i].unpack(), result[i], saved_cuts, i);
}

// The first step of an evaluation enqueued ahead of its frontier: nothing to evaluate once
// the rounds have stopped. One thread.
__global__ void begin_followup_device(const std::uint32_t* halt, const std::uint32_t* listed,
                                      std::uint32_t* words) {
  words[0] = words[1] = 0;
  words[2] = *halt ? 0 : *listed;
}

// More candidates than the buffers hold leave the round to the host. One thread.
__global__ void check_followup_device(std::uint32_t* count, std::uint32_t capacity,
                                      std::uint32_t* halt, std::uint32_t* host_evaluate) {
  if (*count <= capacity) return;
  *count = 0;
  *host_evaluate = 1;
  *halt |= detail::kStopHost;
}

__global__ void materialize_sparse(AigView g, AnalysisView a, CutView cuts, HashView hash,
                                   LibraryView<true> lib, const StoredMatch* matches, const std::uint32_t* count,
                                   SparseClaim* result, std::uint32_t* overflow, const WinnerCut* saved_cuts) {
  const auto i = detail::thread_index();
  if (i >= *count) return;
  const auto match = matches[i].unpack();
  SlimCandidate local{};
  materialize_match(g, a, cuts, hash, lib, match, local, saved_cuts, i);
  auto& dst = result[i];
  dst.replacement.match = match;
  if (local.replacement.match.gain < 0 || local.own_count > kStoredOwn ||
      local.prot_count > kStoredProt) {
    atomicExch(overflow, 1u);
    return;
  }
  dst.own_count = local.own_count;
  dst.prot_count = local.prot_count;
  for (std::uint32_t k = 0; k < local.own_count; ++k) dst.own[k] = local.own[k];
  for (std::uint32_t k = 0; k < local.prot_count; ++k) dst.prot[k] = local.prot[k];
}

// After selection, reuse the claims for a dense list of winners. The original
// matches and cuts are separate from the claims and still indexed by candidate.
struct WinnerInput {
  Match match;
  WinnerCut cut;
};
static_assert(sizeof(WinnerInput) <= sizeof(SparseClaim));

__global__ void gather_winner_cuts(CutView cuts, LibraryView<true> lib, const StoredMatch* matches,
                                   const std::uint32_t* slots, std::uint32_t winners,
                                   WinnerInput* packed, const WinnerCut* saved_cuts) {
  const auto i = detail::thread_index();
  if (i >= winners) return;
  const auto index = slots[i];
  const auto match = matches[index].unpack();
  packed[i].match = match;
  if ((match.slot & kFactoredSlotBit) || match.slot == kCascadeSlot) return;
  if (saved_cuts) {
    packed[i].cut = saved_cuts[index];
    return;
  }
  const auto cut = load_cut(cuts, lib, match.root, match.slot);
  // load_cut masks the stored size to 3 bits. Only four leaves are packed.
  const auto leaves = cut.size < kMaxCutLeaves ? cut.size : kMaxCutLeaves;
  WinnerCut dst{};
  for (std::uint32_t k = 0; k < leaves; ++k) dst.leaves[k] = cut.leaves[k];
  dst.meta = cut.truth | (leaves << 16);
  packed[i].cut = dst;
}

__global__ void rebuild_winners(AigView g, AnalysisView a, HashView hash, LibraryView<true> lib,
                                const WinnerInput* packed, std::uint32_t winners,
                                ReplacementRecord* records, std::uint32_t* winner_by_root) {
  const auto i = detail::thread_index();
  if (i >= winners) return;
  const auto match = packed[i].match;
  SlimCandidate local{};
  materialize_match(g, a, {}, hash, lib, match, local, &packed[i].cut, 0);
  records[i] = local.replacement;
  winner_by_root[match.root] = i + 1;
}

RepRef ref(Lit lit, std::uint32_t node_count) {
  const auto id = lit_id(lit);
  return id < node_count ? RepRef::old_lit(lit) : RepRef::local(id - node_count, lit_is_complement(lit));
}

void unpack_replacement(const ReplacementRecord& p, std::uint32_t node_count, Candidate& c) {
  c.root = p.match.root;
  c.gain = p.match.gain;
  c.new_level = p.match.level;
  c.cut_slot = static_cast<std::uint8_t>(p.match.slot);
  c.subgraph = static_cast<std::uint16_t>(p.match.sub);
  c.rep.roots = {c.root};
  c.rep.outputs = {ref(p.output, node_count)};
  c.rep.ands.resize(p.and_count);
  for (std::uint32_t k = 0; k < p.and_count; ++k) {
    c.rep.ands[k] = {ref(p.ands[2 * k], node_count), ref(p.ands[2 * k + 1], node_count)};
  }
  c.own.clear();
  c.prot.clear();
}

void unpack_candidate(const PackedCandidate& p, std::uint32_t node_count, Candidate& c) {
  unpack_replacement(p.replacement, node_count, c);
  c.own.assign(p.own, p.own + p.own_count);
  std::ranges::sort(c.own);
  c.prot.assign(p.prot, p.prot + p.prot_count);
  std::ranges::sort(c.prot);
  c.prot.erase(std::unique(c.prot.begin(), c.prot.end()), c.prot.end());
}

Status download_replacements(const ReplacementRecord* records, std::uint32_t winners,
                             std::uint32_t node_count, std::vector<Candidate>& out,
                             cudaStream_t stream) {
  if (winners == 0) {
    out.clear();
    return {};
  }
  const auto host = std::make_unique_for_overwrite<ReplacementRecord[]>(winners);
  if (auto status = detail::copy_and_wait(host.get(), records,
          std::size_t{winners} * sizeof(ReplacementRecord), cudaMemcpyDeviceToHost, stream);
      !status) return status;
  out.resize(winners);
  for (std::uint32_t i = 0; i < winners; ++i) unpack_replacement(host[i], node_count, out[i]);
  return {};
}

}  // namespace

Status CandidateEvaluator::run(const DeviceAig& graph, const DeviceAnalysis& analysis,
                               DeviceCutSet& cuts, std::uint32_t max_depth,
                               std::vector<Candidate>& out, bool allow_zero_gain, cudaStream_t stream) {
  return run_impl(graph, analysis, cuts, max_depth, &out, nullptr, allow_zero_gain, stream);
}

Status CandidateEvaluator::run_selected(const DeviceAig& graph, const DeviceAnalysis& analysis,
                                        DeviceCutSet& cuts, std::uint32_t max_depth,
                                        std::vector<Candidate>& out, SelectionStats& stats,
                                        bool allow_zero_gain, cudaStream_t stream) {
  stats = {};
  return run_impl(graph, analysis, cuts, max_depth, &out, &stats, allow_zero_gain, stream);
}

Status CandidateEvaluator::run_device(const DeviceAig& graph, const DeviceAnalysis& analysis,
                                      DeviceCutSet& cuts, std::uint32_t max_depth,
                                      bool allow_zero_gain, cudaStream_t stream,
                                      const std::uint8_t* active) {
  return run_impl(graph, analysis, cuts, max_depth, nullptr, nullptr, allow_zero_gain, stream, active);
}

Status CandidateEvaluator::run_impl(const DeviceAig& graph, const DeviceAnalysis& analysis,
                                    DeviceCutSet& cuts, std::uint32_t max_depth,
                                    std::vector<Candidate>* out, SelectionStats* selection,
                                    bool allow_zero_gain, cudaStream_t stream,
                                    const std::uint8_t* active, detail::AlapCuts* plan,
                                    std::uint8_t* found) {
  selected_view_ = {};
  const auto g = graph.view();
  if (!g.node_count || analysis.revision_ != graph.revision_ ||
      !analysis.view().node_count ||
      (!plan && (cuts.revision_ != graph.revision_ || !cuts.view().node_count))) {
    return std::unexpected("GPU evaluation requires analysis and cuts of the current graph");
  }
  const auto n = g.node_count - g.first_and;
  const bool resident = out == nullptr;
  // Recycled cuts are scored and rebuilt against the expanded library.
  if (plan && !resident) return std::unexpected("GPU cut recycling requires a resident pass");
  if (!n && !resident) {
    out->clear();
    return {};
  }
  if (n && g.node_count > (kMaxNodeId >> 1)) {
    return std::unexpected("GPU candidate old node IDs exceed the replacement reference limit");
  }
  std::uint32_t* count = nullptr;
  std::uint32_t* selected = nullptr;
  StoredMatch* matches = nullptr;
  constexpr auto header_words = 2;
  constexpr auto match_words = sizeof(StoredMatch) / sizeof(std::uint32_t);
  const auto allocate_matches = [&](std::uint32_t capacity) -> Status {
    const auto words = header_words + std::size_t{capacity} * match_words;
    // A resident pass has no reader left for the previous table.
    const auto status = resident ? matches_.reserve_released(words) : matches_.reserve(words);
    if (!status) return status;
    // Adjacent counts let an exceptional readback fetch both in one transfer.
    count = matches_.data();
    selected = count + 1;
    matches = reinterpret_cast<StoredMatch*>(count + 2);
    return detail::check(cudaMemsetAsync(count, 0, 2 * sizeof(*count), stream),
                         "initialize GPU candidate and winner counts");
  };
  // Zero-gain passes can match most roots. Use the slots already allocated
  // before asking for growth, including after an overflow on an earlier pass.
  constexpr auto header_bytes = header_words * sizeof(std::uint32_t);
  const auto reserved = (std::max(matches_.bytes(), header_bytes) - header_bytes) / sizeof(StoredMatch);
  const auto initial = allow_zero_gain ? n - n / 3 : n / 4;
  // A resident pass sizes the table by the matches it expects and reads the count back.
  // Recycling would have to repeat cut enumeration on match overflow.
  // Independent cuts are searched again on overflow like the resident table; dependent cuts
  // would also have to repeat their schedule.
  const bool sparse_matches = resident && (!plan || plan->independent);
  auto capacity = sparse_matches
      ? static_cast<std::uint32_t>(std::clamp<std::size_t>(reserved, initial, n)) : n;
  if (auto status = allocate_matches(capacity); !status) {
    if ((plan && !plan->independent) || !resident || !allow_zero_gain || capacity <= n / 4 ||
        status.error() != std::string("cudaMalloc: ") + cudaGetErrorString(cudaErrorMemoryAllocation))
      return status;
    // A smaller first allocation can still fit when the actual batch is sparse.
    cudaGetLastError();
    capacity = n / 4;
    if (auto fallback = allocate_matches(capacity); !fallback) return fallback;
  }
  if (!n) {
    selected_view_ = {count, selected, nullptr, nullptr};
    return {};
  }
  if (!library_graphs_) {
    if (auto status = upload_library(library_, library_graphs_, stream); !status) return status;
  }
  const LibraryView<false> lib{library_.data(), library_.data() + kGraphOffset + library_graphs_};
  const LibraryView<true> expanded_lib{lib.table, lib.nodes};
  HashView hash;
  const bool reuse_hash = hash_revision_ == graph.revision_;
  hash_revision_ = 0;
  if (auto status = detail::prepare_hash(g, hash_, hash, stream, reuse_hash); !status)
    return status;
  hash_revision_ = graph.revision_;
  using detail::blocks;
  using detail::kBlockSize;
  // Later matches expose more sharing across rounds on shallow scheduled cuts.
  const bool prefer_later_ties = allow_zero_gain;
  const auto evaluate = [&] {
    const auto launch = [&](auto library) {
      evaluate_roots<<<(n + kEvalWarps - 1) / kEvalWarps, kBlockSize, 0, stream>>>(
          g, analysis.view(), cuts.view(), hash, library, max_depth, allow_zero_gain ? 0 : 1,
          prefer_later_ties, capacity, count, matches, active, nullptr, nullptr, 0, nullptr,
          found);
    };
    if (resident) launch(expanded_lib);
    else launch(lib);
    return detail::check(cudaGetLastError(), "evaluate_roots");
  };
  WinnerCut* saved_cuts = nullptr;
  const auto run_plan = [&]() -> Status {
    // A saved cut goes with each stored match, so the table is as long as the matches.
    if (auto status = plan->reserve(plan->winners,
                                    std::size_t{capacity} * sizeof(WinnerCut) / sizeof(*count));
        !status) return status;
    saved_cuts = reinterpret_cast<WinnerCut*>(plan->winners.data());
    for (std::size_t batch = 1; batch < plan->batches.size(); ++batch) {
      const auto first = plan->batches[batch - 1], next = plan->batches[batch];
      const auto width = plan->begin[next] - plan->begin[first];
      if (width) {
        if (auto status = plan->enumerate(g, analysis.view(), first, next, stream); !status)
          return status;
        evaluate_roots<true, true><<<(width + kEvalWarps - 1) / kEvalWarps, kBlockSize, 0, stream>>>(
            g, analysis.view(), plan->cuts, hash, expanded_lib, max_depth, allow_zero_gain ? 0 : 1,
            prefer_later_ties, capacity, count, matches, nullptr,
            plan->nodes(first), plan->place, width, saved_cuts, found, nullptr,
            plan->independent ? plan->root_base(first) : 0);
        if (auto status = detail::check(cudaGetLastError(), "evaluate ALAP cuts"); !status)
          return status;
      }
      if (auto status = plan->release_slots(first, next, stream); !status) return status;
    }
    return {};
  };
  if (plan) {
    if (auto status = run_plan(); !status) return status;
  } else if (auto status = evaluate(); !status) {
    return status;
  }

  std::uint32_t size = n;
  const auto read_count = [&] {
    return detail::copy_and_wait(&size, count, sizeof(size), cudaMemcpyDeviceToHost, stream);
  };
  if (auto status = read_count(); !status) return status;
  if (size > capacity) {
    if (plan && !plan->independent)
      return std::unexpected("GPU cut recycling exceeded one match per AND");
    // The first pass counted all matches but stored only those that fit.
    capacity = size;
    if (auto status = allocate_matches(capacity); !status) return status;
    if (auto status = plan ? run_plan() : evaluate(); !status) return status;
    if (auto status = read_count(); !status) return status;
    if (size > capacity) return std::unexpected("GPU rewrite match count changed on retry");
  }
  // Give the cut pool back before claims are built; only an overflow needs it again.
  if (plan) {
    if (auto status = plan->pool.discard(); !status) return status;
    if (auto status = plan->schedule.discard(); !status) return status;
  }
  if (size == 0) {
    if (resident) selected_view_ = {count, selected, nullptr, nullptr};
    else out->clear();
    return {};
  }
  const auto bytes = std::size_t{size} * sizeof(PackedCandidate);
  bool compact = resident;
  if (compact) {
    const auto words = std::size_t{size} * sizeof(SparseClaim) / sizeof(std::uint32_t);
    if (auto status = results_.reserve_released(words); !status) return status;
    auto* claims = reinterpret_cast<SparseClaim*>(results_.data());
    // The winner count is still zero and can signal a claim that needs more space.
    materialize_sparse<<<blocks(size), kBlockSize, 0, stream>>>(g, analysis.view(), cuts.view(),
        hash, expanded_lib, matches, count, claims, selected, saved_cuts);
    if (auto status = detail::check(cudaGetLastError(), "materialize_sparse"); !status) return status;
    std::uint32_t overflow;
    if (auto status = detail::copy_and_wait(&overflow, selected, sizeof(overflow),
                                           cudaMemcpyDeviceToHost, stream); !status) return status;
    compact = !overflow;
    if (overflow) {
      if (auto status = detail::check(cudaMemsetAsync(selected, 0, sizeof(*selected), stream),
                                      "reset GPU winner count"); !status) return status;
    }
  }
  if (!compact) {
    if (auto status = results_.reserve_released(bytes / sizeof(std::uint32_t)); !status) return status;
    auto* result = results_.data();
    // The full candidate test API copies the unused own and prot tails.
    if (!resident && !selection) {
      if (auto status = detail::check(cudaMemsetAsync(result, 0, bytes, stream),
                                      "initialize GPU candidate records"); !status) return status;
    }
    const auto launch = [&](auto library) {
      materialize<PackedCandidate><<<blocks(size), kBlockSize, 0, stream>>>(g, analysis.view(),
          cuts.view(), hash, library, matches, count, reinterpret_cast<PackedCandidate*>(result), saved_cuts);
    };
    if (resident) launch(expanded_lib);
    else launch(lib);
  }
  if (auto status = detail::check(cudaGetLastError(), "materialize"); !status) return status;
  if (plan && !compact) {
    if (auto status = plan->winners.discard(); !status) return status;
  }
  auto* result = results_.data();
  if (resident || selection) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    SelectedView view;
    const auto chosen = [&](auto* candidates) {
      return detail::choose_candidates(g.node_count, size, candidates, count, selected, claims_,
                                       selected_, resident, view, stream, resident);
    };
    if (auto status = compact ? chosen(reinterpret_cast<SparseClaim*>(result))
                             : chosen(reinterpret_cast<PackedCandidate*>(result));
        !status) return status;
    if (compact) {
      std::uint32_t winners = 0;
      if (auto status = detail::copy_and_wait(&winners, selected, sizeof(winners),
                                              cudaMemcpyDeviceToHost, stream);
          !status) return status;
      const auto nodes = g.node_count;
      auto* packed = reinterpret_cast<WinnerInput*>(result);
      if (winners != 0) {
        gather_winner_cuts<<<blocks(winners), kBlockSize, 0, stream>>>(cuts.view(), expanded_lib,
            matches, selected_.data() + nodes, winners, packed, saved_cuts);
        if (auto status = detail::check(cudaGetLastError(), "gather_winner_cuts"); !status)
          return status;
      }
      // WordBuffer::discard calls cudaDeviceSynchronize before cudaFree,
      // so the gather finishes before either input can be freed or reused.
      if (auto status = claims_.discard(); !status) return status;
      cuts.view_ = {};
      cuts.revision_ = 0;
      if (auto status = plan ? plan->winners.discard() : cuts.storage_.discard(); !status)
        return status;
      if (winners != 0) {
        // Reconstruct the root map in winner order instead of saving and restoring
        // the entire table across a possible reallocation of selected_.
        constexpr auto record_words = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
        if (auto status = selected_.reserve_released(nodes + std::size_t{winners} * record_words);
            !status) return status;
        if (auto status = detail::check(cudaMemsetAsync(selected_.data(), 0,
                nodes * sizeof(std::uint32_t), stream), "clear GPU winner indices"); !status)
          return status;
        auto* records = reinterpret_cast<ReplacementRecord*>(selected_.data() + nodes);
        rebuild_winners<<<blocks(winners), kBlockSize, 0, stream>>>(g, analysis.view(), hash,
            expanded_lib, packed, winners, records, selected_.data());
        if (auto status = detail::check(cudaGetLastError(), "rebuild_winners"); !status)
          return status;
        view.records = records;
      }
      // With zero winners, choose_candidates already cleared this map.
      // Otherwise refresh the pointer after the possible reallocation.
      view.winner_by_root = selected_.data();
    }
    if (resident) selected_view_ = view;
    if (selection) {
      std::uint32_t winners;
      if (auto status = detail::copy_and_wait(&winners, selected, sizeof(winners),
              cudaMemcpyDeviceToHost, stream); !status) return status;
      selection->candidates = size;
      selection->rounds = view.waves;
      selection->time_ns =
          std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
      return download_replacements(view.records, winners, g.node_count, *out, stream);
    }
    return {};
  }
  const auto host = std::make_unique_for_overwrite<PackedCandidate[]>(size);
  if (auto status = detail::copy_and_wait(host.get(), result, bytes, cudaMemcpyDeviceToHost, stream);
      !status) return status;

  out->resize(size);
  for (std::uint32_t i = 0; i < size; ++i) unpack_candidate(host[i], g.node_count, (*out)[i]);
  return {};
}

Status CandidateEvaluator::run_followup(const FollowupInput& in, const detail::HashView& hash,
                                        std::uint32_t max_depth, const unsigned* leaves,
                                        std::uint32_t& candidates, std::uint32_t& winners,
                                        const ResubSearchOptions* resub) {
  selected_view_ = {};
  candidates = winners = 0;
  if (!in.count) return {};
  if (!in.roots) return std::unexpected("GPU follow-up requires a root list");
  if (in.graph.node_count > (kMaxNodeId >> 1))
    return std::unexpected("GPU candidate old node IDs exceed the replacement reference limit");
  // The selection tables are indexed by node ID and sized by the capacity.
  if (in.capacity < in.graph.node_count || !in.analysis.fanout || !in.analysis.level)
    return std::unexpected("GPU follow-up requires the analysis and node capacity of its graph");
  if (resub && leaves)
    return std::unexpected("GPU follow-up takes either refactor leaves or resub options");
  if (auto status = resub    ? resub_followup(in, max_depth, *resub, candidates)
                    : leaves ? refactor_followup(in, hash, max_depth, *leaves, candidates)
                             : rewrite_followup(in, hash, max_depth, candidates);
      !status) return status;
  if (!candidates) return {};
  return detail::copy_and_wait(&winners, selected_view_.count, sizeof(winners),
                               cudaMemcpyDeviceToHost, nullptr);
}

Status CandidateEvaluator::rewrite_followup(const FollowupInput& in, const detail::HashView& hash,
                                            std::uint32_t max_depth, std::uint32_t& candidates) {
  const auto g = in.graph;
  const auto n = in.count;
  constexpr auto match_words = sizeof(StoredMatch) / sizeof(std::uint32_t);
  constexpr auto cut_words = sizeof(WinnerCut) / sizeof(std::uint32_t);
  // Counts, one match per root, and the cut each match used.
  if (auto status = matches_.reserve(kFollowupHeader + std::size_t{n} * (match_words + cut_words));
      !status) return status;
  auto* count = matches_.data();
  auto* selected = count + 1;
  auto* matches = reinterpret_cast<StoredMatch*>(count + kFollowupHeader);
  auto* saved_cuts = reinterpret_cast<WinnerCut*>(count + kFollowupHeader +
                                                  std::size_t{n} * match_words);
  if (auto status = detail::check(cudaMemsetAsync(count, 0, 2 * sizeof(*count)),
                                  "initialize GPU candidate and winner counts"); !status)
    return status;
  if (!library_graphs_) {
    if (auto status = upload_library(library_, library_graphs_, nullptr); !status) return status;
  }
  const LibraryView<true> lib{library_.data(), library_.data() + kGraphOffset + library_graphs_};
  // Four waves amortize the launch cost without keeping cuts for the whole frontier.
  // Both kernels use the default stream. Once evaluation saves a match's cut, the
  // next chunk can overwrite the scratch. Select once across all chunks below.
  detail::DeviceFill fill;
  if (auto status = detail::device_fill(fill); !status) return status;
  using detail::blocks;
  using detail::kBlockSize;
  if (!fill.resident_threads || fill.resident_threads > UINT32_MAX / 4)
    return std::unexpected("Invalid GPU rewrite follow-up batch size");
  const auto batch = 4u * fill.resident_threads;
  for (std::uint32_t first = 0; first < n;) {
    const auto width = std::min(n - first, batch);
    const auto* roots = in.roots + first;
    CutView cuts;
    if (auto status = enumerate_listed(g, in.analysis.fanout, roots, width, kernel_scratch_, cuts);
        !status) return status;
    evaluate_roots<true, true, true><<<(width + kEvalWarps - 1) / kEvalWarps, kBlockSize>>>(
        g, in.analysis, cuts, hash, lib, max_depth, 1, false, n, count, matches, nullptr, roots,
        nullptr, width, saved_cuts, in.found);
    if (auto status = detail::check(cudaGetLastError(), "evaluate follow-up roots"); !status)
      return status;
    first += width;
  }
  if (auto status = detail::copy_and_wait(&candidates, count, sizeof(candidates),
                                          cudaMemcpyDeviceToHost, nullptr); !status) return status;
  if (!candidates) return {};
  const auto words = std::size_t{candidates} * sizeof(PackedCandidate) / sizeof(std::uint32_t);
  if (auto status = results_.reserve(words); !status) return status;
  auto* result = reinterpret_cast<PackedCandidate*>(results_.data());
  materialize<PackedCandidate><<<blocks(candidates), kBlockSize>>>(
      g, in.analysis, CutView{}, hash, lib, matches, count, result, saved_cuts);
  if (auto status = detail::check(cudaGetLastError(), "materialize follow-up candidates"); !status)
    return status;
  return detail::choose_candidates(in.capacity, candidates, result, count, selected, claims_,
                                   selected_, false, selected_view_, nullptr, false, true);
}

CandidateEvaluator::FollowupCapacity CandidateEvaluator::followup_capacity() const {
  constexpr auto match_words = sizeof(StoredMatch) / sizeof(std::uint32_t);
  constexpr auto cut_words = sizeof(WinnerCut) / sizeof(std::uint32_t);
  const auto words = [](const detail::WordBuffer& b) { return b.bytes() / sizeof(std::uint32_t); };
  FollowupCapacity out;
  if (!library_graphs_ || words(matches_) < kFollowupHeader) return out;
  const auto roots = std::min((words(matches_) - kFollowupHeader) / (match_words + cut_words),
                              words(kernel_scratch_) / listed_cut_words(1));
  out.roots = static_cast<std::uint32_t>(std::min<std::size_t>(roots, ~0u));
  // The device layout keeps a winner slot and a record per candidate in the winner buffer
  // the host round left, so device rounds allocate nothing the host round did not.
  constexpr auto record_words = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
  out.candidates = static_cast<std::uint32_t>(std::min<std::size_t>(
      {words(results_) * sizeof(std::uint32_t) / sizeof(PackedCandidate), out.roots,
       words(selected_) / (record_words + 1)}));
  return out;
}

Status CandidateEvaluator::prepare_followup_device(const FollowupInput& in,
                                                   FollowupCapacity capacity) {
  // The selection keeps the device-only layout of choose_candidates for this many
  // candidates, so the enqueued rounds allocate nothing.
  const auto nodes = in.capacity;
  const auto size = capacity.candidates;
  if (auto status = claims_.reserve(detail::claim_words(nodes, size)); !status) return status;
  const auto record_words = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
  return selected_.reserve(size + std::size_t{size} * record_words);
}

Status CandidateEvaluator::rewrite_followup_device(const FollowupInput& in,
                                                   const detail::HashView& hash,
                                                   std::uint32_t max_depth,
                                                   FollowupCapacity capacity, std::uint32_t grid,
                                                   cudaStream_t stream) {
  // The graph may grow by the time this runs: node IDs below the slot count are old nodes
  // and the replacements number their own ANDs from it.
  auto g = in.graph;
  g.node_count = in.capacity;
  auto a = in.analysis;
  a.node_count = in.capacity;
  const auto roots = capacity.roots;
  constexpr auto match_words = sizeof(StoredMatch) / sizeof(std::uint32_t);
  auto* count = matches_.data();
  auto* selected = count + 1;
  auto* listed = count + 2;
  auto* matches = reinterpret_cast<StoredMatch*>(count + kFollowupHeader);
  auto* saved_cuts = reinterpret_cast<WinnerCut*>(count + kFollowupHeader +
                                                  std::size_t{roots} * match_words);
  begin_followup_device<<<1, 1, 0, stream>>>(in.halt, in.listed, count);
  const LibraryView<true> lib{library_.data(), library_.data() + kGraphOffset + library_graphs_};
  CutView cuts;
  // Each warp evaluates one root. Give variable-cost work a wider grid than
  // the one-thread-per-node follow-up kernels, bounded by the root capacity.
  const auto search_grid = std::min(grid * 16u, 1 + (roots - 1) / kEvalWarps);
  if (auto status = enumerate_listed_device(g, a.fanout, in.roots, listed, roots,
                                            kernel_scratch_.data(), cuts, search_grid, stream);
      !status) return status;
  using detail::kBlockSize;
  evaluate_roots<true, true, true><<<search_grid, kBlockSize, 0, stream>>>(
      g, a, cuts, hash, lib, max_depth, 1, false, capacity.candidates, count, matches, nullptr,
      in.roots, nullptr, roots, saved_cuts, in.found, listed);
  check_followup_device<<<1, 1, 0, stream>>>(count, capacity.candidates, in.stop,
                                             in.host_evaluate);
  if (auto status = detail::check(cudaGetLastError(), "evaluate follow-up roots"); !status)
    return status;
  auto* result = reinterpret_cast<PackedCandidate*>(results_.data());
  materialize<PackedCandidate><<<grid, kBlockSize, 0, stream>>>(
      g, a, CutView{}, hash, lib, matches, count, result, saved_cuts);
  if (auto status = detail::check(cudaGetLastError(), "materialize follow-up candidates"); !status)
    return status;
  return detail::choose_candidates(in.capacity, capacity.candidates, result, count, selected,
                                   claims_, selected_, false, selected_view_, stream, false, true,
                                   true);
}

}  // namespace aig::gpu
