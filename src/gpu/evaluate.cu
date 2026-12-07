#include "gpu/evaluate.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>

#include "alap.cuh"
#include "eval/factor.hpp"
#include "choose.cuh"
#include "hash.cuh"
#include "internal.cuh"
#include "selection.cuh"

namespace aig::gpu {
namespace {

constexpr std::uint32_t kMffcCap = 48;
// These three large graphs stay within 6 own nodes. The compute buffer remains 48.
constexpr std::uint32_t kStoredOwn = 6;
constexpr std::uint32_t kStoredProt = 14;
constexpr std::uint32_t kMaxLocal = rwr::kMaxSubgraphNodes;
constexpr NodeId kNone = 0xffffffffu;

// GPU evaluation caps old IDs at 30 bits. The free slot bit tags
// a match carrying two old literals instead of a cut and subgraph index.
constexpr std::uint32_t kFactoredSlotBit = 1u << 31;
constexpr std::size_t kPermOffset = rwr::kNumTruths;
constexpr std::size_t kClassOffset = kPermOffset + rwr::kNumPerms;
constexpr std::size_t kGraphOffset = kClassOffset + rwr::kNumClasses + 1;
constexpr std::uint32_t kXorClass = 180;  // 0x0ff0, canonical inputs 2 and 3.
constexpr std::uint8_t kXorA = 2 * (rwr::kSubgraphFirstInput + 2);
constexpr std::uint8_t kXorB = 2 * (rwr::kSubgraphFirstInput + 3);
constexpr std::uint8_t kXorAnd = 2 * rwr::kSubgraphFirstNode;
// This equivalent XOR form can reuse a&b or !a&!b already present in the AIG.
constexpr rwr::SubgraphNode kXorNodes[] = {
    {kXorA, kXorB}, {kXorA ^ 1u, kXorB ^ 1u}, {kXorAnd ^ 1u, (kXorAnd + 2u) ^ 1u}};
constexpr rwr::Subgraph kXorVariant{kXorNodes, kXorAnd + 4u};

// These data come from the BSD-3-Clause CULS rewrite library.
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
    return Expanded ? kCulsDeviceGraphs : table + kClassOffset;
  }

  __device__ const std::uint32_t* edges() const {
    return Expanded ? kCulsDeviceGraphs + rwr::kNumClasses + 1 + kCulsGraphCount : nodes;
  }
};

Status upload_library(detail::WordBuffer& buffer, std::uint32_t& graph_count, cudaStream_t stream) {
  std::vector<std::uint32_t> table(kGraphOffset), edges;
  for (std::uint32_t i = 0; i < rwr::kNumTruths; ++i) {
    const auto [cls, perm, phase] = rwr::npn_lookup(static_cast<std::uint16_t>(i));
    // Keep ABC's original class and the complementary class used by the expanded library.
    const auto expanded = cls ? cls : rwr::npn_lookup(static_cast<std::uint16_t>(i ^ 0xffffu)).cls;
    table[i] = cls | (std::uint32_t{perm} << 8) | (std::uint32_t{phase} << 16) |
               (std::uint32_t{expanded} << 24);
  }
  for (std::uint8_t i = 0; i < rwr::kNumPerms; ++i) {
    const auto& p = rwr::permutation(i);
    table[kPermOffset + i] = p[0] | (p[1] << 2) | (p[2] << 4) | (p[3] << 6);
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

// One selected cut: four leaf ids plus the truth table and the leaf count.
struct WinnerCut {
  NodeId leaves[kMaxCutLeaves];
  std::uint32_t meta;
};

__device__ WinnerCut pack_cut(const EvalCut& cut) {
  WinnerCut stored{};
  const unsigned size = cut.size < kMaxCutLeaves ? cut.size : kMaxCutLeaves;
  for (unsigned k = 0; k < size; ++k) stored.leaves[k] = cut.leaves[k];
  stored.meta = cut.truth | (size << 16);
  return stored;
}

template <bool Expanded>
__device__ EvalCut unpack_cut(const WinnerCut& stored, LibraryView<Expanded> lib) {
  EvalCut cut{};
  cut.truth = stored.meta & 0xffffu;
  cut.size = min(stored.meta >> 16, static_cast<unsigned>(kMaxCutLeaves));
  cut.info = lib.npn(cut.truth);
  for (unsigned k = 0; k < kMaxCutLeaves; ++k) cut.leaves[k] = stored.leaves[k];
  return cut;
}

template <bool Expanded, bool kPacked = false>
__device__ EvalCut load_cut(CutView cuts, LibraryView<Expanded> lib, NodeId root, std::uint32_t slot) {
  EvalCut cut{};
  const std::size_t plane = slot - 1;
  const auto index = plane * cuts.node_count + root;
  std::uint32_t meta;
  const detail::PackedCut* packed = nullptr;
  if constexpr (kPacked) {
    packed = reinterpret_cast<const detail::PackedCut*>(cuts.leaves) +
        (std::size_t{root} * (kMaxCutsPerNode - 1) + plane);
    meta = packed->meta;
  } else {
    meta = cuts.metadata[index];
  }
  cut.truth = meta & 0xffffu;
  cut.size = min((meta >> 26) & 7u, static_cast<unsigned>(kMaxCutLeaves));
  cut.info = lib.npn(cut.truth);
  for (std::uint32_t i = 0; i < cut.size; ++i) {
    cut.leaves[i] = kPacked ? packed->leaves[i]
        : cuts.leaves[(plane * kMaxCutLeaves + i) * cuts.node_count + root];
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
  Pending pending[2 * kMffcCap];
  std::uint32_t count = 1, pending_count = 0;
  own[0] = root;
  for (std::uint32_t i = 0; i < count; ++i) {
    const NodeId node = own[i];
    const NodeId fanins[] = {g.fanin0[node] >> 1, g.fanin1[node] >> 1};
    for (const NodeId f : fanins) {
      if (f < g.first_and) continue;
      const auto refs = a.fanout[f];
      if (refs > 2 * kMffcCap || has_node(cut.leaves, cut.size, f)) continue;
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
  const auto perm = lib.table[kPermOffset + ((cut.info >> 8) & 0xffu)];
  const auto phase = cut.info >> 16;
  const auto* classes = lib.class_offsets();
  const auto rec = classes[rwr::kNumClasses + 1 + classes[cut.info & 0xffu] + sub];
  const auto* edges = lib.edges() + (rec & 0xffffu);
  const auto count = (rec >> 16) & 0xffu;
  Lit map[first + kMaxLocal];
  std::uint32_t levels[kMaxLocal];
  map[0] = 0;
  for (std::uint32_t i = 0; i < 4; ++i) {
    map[1 + i] = (cut.leaves[(perm >> (2 * i)) & 3u] << 1) ^ ((phase >> i) & 1u);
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

template <bool Expanded, bool kAlap = false>
__global__ void evaluate_roots(AigView g, AnalysisView a, CutView cuts, HashView hash,
                               LibraryView<Expanded> lib, std::uint32_t max_depth, std::int32_t min_gain,
                               bool narrow_deep, bool preserve_zero_gain_levels, bool prefer_later_ties,
                               std::uint32_t capacity, std::uint32_t* count,
                               Match* matches, const std::uint8_t* active,
                               const NodeId* nodes = nullptr, const NodeId* place = nullptr,
                               unsigned width = 0, WinnerCut* saved = nullptr) {
  __shared__ WarpCut shared_cuts[kEvalWarps][kMaxCutsPerNode];
  constexpr unsigned kAll = 0xffffffffu;
  if (*a.depth > max_depth) return;
  const auto lane = threadIdx.x & 31u;
  const auto warp = threadIdx.x >> 5;
  const auto i = blockIdx.x * kEvalWarps + warp;
  if (i >= (kAlap ? width : g.node_count - g.first_and)) return;
  const auto root = kAlap ? nodes[i] : g.first_and + i;
  if ((active && !active[root]) || a.fanout[root] == 0) return;
  const std::uint64_t limit = std::uint64_t{max_depth} + 1;
  WarpCut* const wc = shared_cuts[warp];
  const NodeId physical = kAlap ? place[root] : root;
  const std::uint32_t ncuts = cuts.count[physical];

  std::uint32_t trials = 0;
  if (lane >= 1 && lane < ncuts) {
    WarpCut& w = wc[lane];
    w.cut = load_cut<Expanded, kAlap>(cuts, lib, physical, lane);
    const auto& cut = w.cut;
    const auto cls = cut.info & 0xffu;
    const auto* classes = lib.class_offsets();
    const auto subs = classes[cls + 1] - classes[cls] -
                      (!narrow_deep && cls == kXorClass);
    bool skip = (cut.size >= 2 && subs == 0) ||
                (cut.size == 0 && cut.truth != 0 && cut.truth != 0xffffu) ||
                (cut.size == 1 && cut.truth != 0xaaaau && cut.truth != 0x5555u);
    if (!skip) {
      std::uint32_t ones = 0;
      for (std::uint32_t leaf = 0; leaf < cut.size; ++leaf) ones += a.fanout[cut.leaves[leaf]] == 1;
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
      if (trial.output != kLitInvalid && std::uint64_t{trial.level} + a.rev_level[root] <= limit) {
        const auto gain = static_cast<std::int32_t>(w.nown) - trial.cost;
        if (!(gain == 0 && preserve_zero_gain_levels && trial.level > a.level[root])) {
          const Best cand{gain, trial.level, c, sub, t};
          if (better(cand, mine, prefer_later_ties)) mine = cand;
        }
      }
    }
    warp_gain = __reduce_max_sync(kAll, mine.gain);
  }
  // Every lane ends with the overall winner.
  for (unsigned d = 16; d; d >>= 1) {
    Best other;
    other.gain = __shfl_xor_sync(kAll, mine.gain, d);
    other.level = __shfl_xor_sync(kAll, mine.level, d);
    other.slot = __shfl_xor_sync(kAll, mine.slot, d);
    other.sub = __shfl_xor_sync(kAll, mine.sub, d);
    other.index = __shfl_xor_sync(kAll, mine.index, d);
    if (better(other, mine, prefer_later_ties)) mine = other;
  }
  if (lane != 0) return;
  Match best{root, mine.gain, mine.level, mine.slot, mine.sub};
  ProductFactoring factor;
  if (min_gain == 0 && best.gain <= kProductFactoringGain &&
      find_product_factoring(g.fanin0, g.fanin1, a.fanout, g.first_and, root,
          [&](Lit x, Lit y) { return hash.find(x, y); }, factor)) {
    const auto level = 1 + max(a.level[factor.common >> 1], a.level[factor.alternatives >> 1]);
    if (std::uint64_t{level} + a.rev_level[root] <= limit &&
        (best.gain < kProductFactoringGain || level < best.level)) {
      best = {root, kProductFactoringGain, level,
              kFactoredSlotBit | factor.common, factor.alternatives};
    }
  }
  if (best.level != 0xffffffffu) {
    const auto index = atomicAdd(count, 1u);
    if (!Expanded || index < capacity) {
      matches[index] = best;
      if constexpr (kAlap) {
        if (!(best.slot & kFactoredSlotBit)) saved[index] = pack_cut(wc[best.slot].cut);
      }
    }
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

template <class Stored>
__global__ void materialize(AigView g, AnalysisView a, CutView cuts, HashView hash, LibraryView<false> lib,
                            const Match* matches, const std::uint32_t* count, Stored* result,
                            const WinnerCut* saved = nullptr) {
  const auto i = detail::thread_index();
  if (i >= *count) return;
  const auto match = matches[i];
  EvalCut cut;
  const bool prepared = saved && !(match.slot & kFactoredSlotBit);
  if (prepared) cut = unpack_cut(saved[i], lib);
  materialize_one(g, a, cuts, hash, lib, match, result[i], prepared ? &cut : nullptr);
}

__global__ void materialize_sparse(AigView g, AnalysisView a, CutView cuts, HashView hash,
                                   LibraryView<true> lib, const Match* matches, const std::uint32_t* count,
                                   SparseClaim* result, const WinnerCut* saved = nullptr) {
  const auto i = detail::thread_index();
  if (i >= *count) return;
  SlimCandidate local{};
  const auto match = matches[i];
  EvalCut cut;
  const bool prepared = saved && !(match.slot & kFactoredSlotBit);
  if (prepared) cut = unpack_cut(saved[i], lib);
  materialize_one(g, a, cuts, hash, lib, match, local, prepared ? &cut : nullptr);
  auto& dst = result[i];
  dst.replacement.match = matches[i];
  if (local.replacement.match.gain < 0 || local.own_count > kStoredOwn ||
      local.prot_count > kStoredProt) {
    dst.replacement.match.gain = -0x7fffffff;
    dst.own_count = 0;
    dst.prot_count = 0;
    return;
  }
  dst.own_count = local.own_count;
  dst.prot_count = local.prot_count;
  for (std::uint32_t k = 0; k < local.own_count; ++k) dst.own[k] = local.own[k];
  for (std::uint32_t k = 0; k < local.prot_count; ++k) dst.prot[k] = local.prot[k];
}

__global__ void gather_winner_cuts(CutView cuts, LibraryView<true> lib, const SparseClaim* claims,
                                   const std::uint32_t* slots, std::uint32_t winners,
                                   WinnerCut* packed, const WinnerCut* saved = nullptr) {
  const auto i = detail::thread_index();
  if (i >= winners) return;
  const auto match = claims[slots[i]].replacement.match;
  if (match.slot & kFactoredSlotBit) {
    packed[i] = {};
    return;
  }
  packed[i] = saved ? saved[slots[i]] : pack_cut(load_cut(cuts, lib, match.root, match.slot));
}

__global__ void match_digest(const Match* matches, const unsigned* count, unsigned capacity,
                             unsigned long long* digest) {
  const auto i = detail::thread_index();
  const auto lane = threadIdx.x & 31u;
  unsigned long long sum = 0;
  if (i < *count && i < capacity) {
    const auto m = matches[i];
    sum = m.root;
    for (auto value : {static_cast<unsigned>(m.gain), m.level, m.slot, m.sub}) {
      sum = (sum ^ value) * 0x9e3779b97f4a7c15ull;
      sum ^= sum >> 29;
    }
  }
  auto x = sum;
  for (unsigned d = 16; d; d >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, d);
    x ^= __shfl_down_sync(0xffffffffu, x, d);
  }
  if (!lane) {
    atomicAdd(digest, sum);
    atomicXor(digest + 1, x);
  }
}

__global__ void rebuild_winners(AigView g, AnalysisView a, HashView hash, LibraryView<true> lib,
                                const SparseClaim* claims, const std::uint32_t* slots,
                                const WinnerCut* packed, std::uint32_t winners,
                                ReplacementRecord* records) {
  const auto i = detail::thread_index();
  if (i >= winners) return;
  const auto match = claims[slots[i]].replacement.match;
  EvalCut cut{};
  if (!(match.slot & kFactoredSlotBit)) {
    const auto stored = packed[i];
    cut.truth = stored.meta & 0xffffu;
    const auto stored_size = stored.meta >> 16;
    cut.size = stored_size < kMaxCutLeaves ? stored_size : kMaxCutLeaves;
    cut.info = lib.npn(cut.truth);
    for (std::uint32_t k = 0; k < kMaxCutLeaves; ++k) cut.leaves[k] = stored.leaves[k];
  }
  SlimCandidate local{};
  materialize_one(g, a, {}, hash, lib, match, local,
                  (match.slot & kFactoredSlotBit) ? nullptr : &cut);
  records[i] = local.replacement;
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

Status CandidateEvaluator::run_alap_device(const DeviceAig& graph, const DeviceAnalysis& analysis,
                                           DeviceCutSet& cuts, std::uint32_t max_depth,
                                           bool allow_zero_gain) {
  return run_impl(graph, analysis, cuts, max_depth, nullptr, nullptr, allow_zero_gain, nullptr,
                  nullptr, true);
}

Status CandidateEvaluator::run_impl(const DeviceAig& graph, const DeviceAnalysis& analysis,
                                    DeviceCutSet& cuts, std::uint32_t max_depth,
                                    std::vector<Candidate>* out, SelectionStats* selection,
                                    bool allow_zero_gain, cudaStream_t stream,
                                    const std::uint8_t* active, bool alap) {
  selected_view_ = {};
  const auto g = graph.view();
  if (!g.node_count || analysis.revision_ != graph.revision_ || !analysis.view().node_count ||
      (!alap && (cuts.revision_ != graph.revision_ || !cuts.view().node_count))) {
    return std::unexpected("GPU evaluation requires analysis and cuts of the current graph");
  }
  const auto n = g.node_count - g.first_and;
  const bool resident = out == nullptr;
  if (!n && !resident) {
    out->clear();
    return {};
  }
  if (n && g.node_count > (kMaxNodeId >> 1)) {
    return std::unexpected("GPU candidate old node IDs exceed the replacement reference limit");
  }
  const bool sparse = resident && n >= detail::kSparseCandidateAnds;
  std::uint32_t* count = nullptr;
  std::uint32_t* selected = nullptr;
  Match* matches = nullptr;
  const auto allocate_matches = [&](std::uint32_t capacity) -> Status {
    const auto words = 2 + std::size_t{capacity} * (sizeof(Match) / sizeof(std::uint32_t));
    const auto status = sparse ? matches_.reserve_released(words) : matches_.reserve(words);
    if (!status) return status;
    // Adjacent counts let an exceptional readback fetch both in one transfer.
    count = matches_.data();
    selected = count + 1;
    matches = reinterpret_cast<Match*>(count + 2);
    return detail::check(cudaMemsetAsync(count, 0, 2 * sizeof(*count), stream),
                         "initialize GPU candidate and winner counts");
  };
  // Large graphs read the exact match count before materializing. The first
  // buffer is a quarter of the ANDs and the evaluate kernel runs again when
  // the count does not fit. ALAP recycles cut slots during that kernel, so a
  // second pass would have to enumerate the whole schedule again. One match
  // per AND fits exactly, and that buffer is much smaller than the cut pool.
  std::uint32_t capacity = sparse && !alap ? n / 4 : n;
  if (auto status = allocate_matches(capacity); !status) return status;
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
  const bool narrow = detail::narrow_deep(g, graph.depth());
  const bool preserve_zero_gain_levels = narrow &&
      (n >= 65'536 || detail::narrow_deep(g, graph.depth(), detail::kVeryNarrowWidth));
  // Later matches expose more sharing across rounds on shallow scheduled cuts.
  const bool prefer_later_ties = allow_zero_gain && n >= 8192 && graph.depth() <= 128;
  detail::WordBuffer winner_cuts;
  WinnerCut* saved_cuts = nullptr;
  const auto evaluate = [&]() -> Status {
    if (alap) {
      cuts.view_ = {};
      cuts.revision_ = 0;
      if (auto status = cuts.storage_.discard(); !status) return status;
      detail::AlapCuts plan;
      if (auto status = plan.prepare(g, analysis.view(), graph.depth(),
                                     !std::getenv("AIG_NO_RECYCLE"), stream);
          !status) return status;
      if (std::getenv("AIG_CUT_POOL_STATS"))
        std::fprintf(stderr, "CUT_POOL ands=%u live=%u slots=%u\n", n, plan.peak_live, plan.capacity);
      if (auto status = winner_cuts.reserve(std::size_t{capacity} * sizeof(WinnerCut) / sizeof(*count));
          !status) return status;
      saved_cuts = reinterpret_cast<WinnerCut*>(winner_cuts.data());
      for (unsigned layer = 0; layer < graph.depth(); ++layer) {
        const auto width = plan.width(layer);
        if (width) {
          plan.enumerate(g, analysis.view(), layer, stream);
          const auto blocks_for = (width + kEvalWarps - 1) / kEvalWarps;
          if (sparse) {
            evaluate_roots<true, true><<<blocks_for, kBlockSize, 0, stream>>>(
                g, analysis.view(), plan.cuts, hash, expanded_lib, max_depth, allow_zero_gain ? 0 : 1,
                narrow, preserve_zero_gain_levels, prefer_later_ties, capacity, count, matches, active,
                plan.nodes(layer), plan.place, width, saved_cuts);
          } else {
            evaluate_roots<false, true><<<blocks_for, kBlockSize, 0, stream>>>(
                g, analysis.view(), plan.cuts, hash, lib, max_depth, allow_zero_gain ? 0 : 1,
                narrow, preserve_zero_gain_levels, prefer_later_ties, capacity, count, matches, active,
                plan.nodes(layer), plan.place, width, saved_cuts);
          }
        }
        plan.release_slots(layer, stream);
        if (auto status = detail::check(cudaGetLastError(), "enumerate and evaluate ALAP layer");
            !status) return status;
      }
      return plan.discard();
    }
    const auto launch = [&](auto library) {
      evaluate_roots<<<(n + kEvalWarps - 1) / kEvalWarps, kBlockSize, 0, stream>>>(
          g, analysis.view(), cuts.view(), hash, library, max_depth, allow_zero_gain ? 0 : 1,
          narrow, preserve_zero_gain_levels, prefer_later_ties, capacity, count, matches, active);
    };
    if (sparse) launch(expanded_lib);
    else launch(lib);
    return detail::check(cudaGetLastError(), "evaluate_roots");
  };
  if (auto status = evaluate(); !status) return status;

  std::uint32_t size = n;
  if (!resident || sparse) {
    const auto read_count = [&] {
      return detail::copy_and_wait(&size, count, sizeof(size), cudaMemcpyDeviceToHost, stream);
    };
    if (auto status = read_count(); !status) return status;
    if (size > capacity) {
      // The first pass counted all matches but stored only those that fit.
      capacity = size;
      if (auto status = allocate_matches(capacity); !status) return status;
      if (auto status = evaluate(); !status) return status;
      if (auto status = read_count(); !status) return status;
      if (size > capacity) return std::unexpected("GPU rewrite match count changed on retry");
    }
    if (size == 0) {
      if (resident) selected_view_ = {count, selected, nullptr, nullptr};
      else out->clear();
      return {};
    }
  }
  if (std::getenv("AIG_CUT_MATCH_HASH")) {
    detail::WordBuffer digest;
    if (auto status = digest.reserve(4); !status) return status;
    if (auto status = detail::check(cudaMemsetAsync(digest.data(), 0, 16, stream),
                                    "initialize match hash"); !status) return status;
    // Hash only stored rows. Sparse graphs may count more matches than the first buffer holds.
    match_digest<<<blocks(capacity), kBlockSize, 0, stream>>>(matches, count, capacity,
        reinterpret_cast<unsigned long long*>(digest.data()));
    if (auto status = detail::check(cudaGetLastError(), "compute match hash"); !status) return status;
    unsigned long long host[2];
    if (auto status = detail::copy_and_wait(host, digest.data(), sizeof(host),
                                           cudaMemcpyDeviceToHost, stream); !status) {
      cudaStreamSynchronize(stream);
      return status;
    }
    unsigned hashed = 0;
    if (auto status = detail::copy_and_wait(&hashed, count, sizeof(hashed),
                                           cudaMemcpyDeviceToHost, stream); !status) {
      cudaStreamSynchronize(stream);
      return status;
    }
    std::fprintf(stderr, "MATCHES n=%u sum=%016llx xor=%016llx\n", hashed, host[0], host[1]);
  }
  const auto bytes = sparse ? std::size_t{size} * sizeof(SparseClaim)
                            : std::size_t{size} * sizeof(PackedCandidate);
  const auto words = bytes / sizeof(std::uint32_t);
  if (auto status = sparse ? results_.reserve_released(words) : results_.reserve(words);
      !status) return status;
  auto* result = results_.data();
  // Only the full candidate test API copies the unused own and prot tails.
  if (!resident && !selection) {
    if (auto status = detail::check(cudaMemsetAsync(result, 0, bytes, stream),
                                    "initialize GPU candidate records"); !status) return status;
  }
  if (sparse)
    materialize_sparse<<<blocks(size), kBlockSize, 0, stream>>>(g, analysis.view(), cuts.view(),
        hash, expanded_lib, matches, count, reinterpret_cast<SparseClaim*>(result), saved_cuts);
  else
    materialize<PackedCandidate><<<blocks(size), kBlockSize, 0, stream>>>(g, analysis.view(),
        cuts.view(), hash, lib, matches, count, reinterpret_cast<PackedCandidate*>(result),
        saved_cuts);
  if (auto status = detail::check(cudaGetLastError(), "materialize"); !status) return status;
  if (!sparse && alap) {
    if (auto status = winner_cuts.discard(); !status) return status;
    saved_cuts = nullptr;
  }
  if (resident || selection) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    SelectedView view;
    const auto chosen = [&](auto* candidates) {
      return detail::choose_candidates(g.node_count, size, candidates, count, selected, claims_,
                                       selected_, resident, view, stream, sparse);
    };
    if (auto status = sparse ? chosen(reinterpret_cast<SparseClaim*>(result))
                             : chosen(reinterpret_cast<PackedCandidate*>(result));
        !status) return status;
    if (sparse && resident) {
      std::uint32_t winners = 0;
      if (auto status = detail::copy_and_wait(&winners, selected, sizeof(winners),
                                              cudaMemcpyDeviceToHost, stream);
          !status) return status;
      const auto nodes = g.node_count;
      const auto saved_words = nodes + winners;
      auto* saved = static_cast<std::uint32_t*>(nullptr);
      if (saved_words != 0) {
        if (auto status = detail::check(cudaMalloc(&saved, saved_words * sizeof(*saved)),
                                        "cudaMalloc");
            !status) return status;
        if (auto status = detail::copy_and_wait(saved, selected_.data(),
                                                saved_words * sizeof(*saved),
                                                cudaMemcpyDeviceToDevice, stream);
            !status) {
          cudaStreamSynchronize(stream);
          cudaFree(saved);
          return status;
        }
      }
      const auto record_words = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
      if (auto status = claims_.discard(); !status) {
        cudaStreamSynchronize(stream);
        cudaFree(saved);
        return status;
      }
      WinnerCut* packed = nullptr;
      if (winners != 0) {
        if (auto status = detail::check(cudaMalloc(&packed, std::size_t{winners} * sizeof(WinnerCut)),
                                        "cudaMalloc");
            !status) {
          cudaStreamSynchronize(stream);
          cudaFree(saved);
          return status;
        }
        gather_winner_cuts<<<blocks(winners), kBlockSize, 0, stream>>>(cuts.view(), expanded_lib,
            reinterpret_cast<SparseClaim*>(result), saved + nodes, winners, packed, saved_cuts);
        if (auto status = detail::check(cudaGetLastError(), "gather_winner_cuts"); !status) {
          cudaStreamSynchronize(stream);
          cudaFree(packed);
          cudaFree(saved);
          return status;
        }
      }
      // Gather has read the table. cudaFree of an ordinary allocation is only
      // documented to possibly synchronize, so wait before releasing it.
      if (auto status = detail::check(cudaStreamSynchronize(stream), "GPU winner cuts");
          !status) {
        cudaStreamSynchronize(stream);
        cudaFree(packed);
        cudaFree(saved);
        return status;
      }
      cuts.view_ = {};
      cuts.revision_ = 0;
      if (auto status = cuts.storage_.discard(); !status) {
        cudaStreamSynchronize(stream);
        cudaFree(packed);
        cudaFree(saved);
        return status;
      }
      if (auto status = selected_.reserve_released(nodes + std::size_t{winners} * record_words);
          !status) {
        cudaStreamSynchronize(stream);
        cudaFree(packed);
        cudaFree(saved);
        return status;
      }
      if (saved != nullptr) {
        if (auto status = detail::copy_and_wait(selected_.data(), saved, nodes * sizeof(*saved),
                                                cudaMemcpyDeviceToDevice, stream);
            !status) {
          cudaStreamSynchronize(stream);
          cudaFree(packed);
          cudaFree(saved);
          return status;
        }
        auto* records = reinterpret_cast<ReplacementRecord*>(selected_.data() + nodes);
        if (winners != 0)
          rebuild_winners<<<blocks(winners), kBlockSize, 0, stream>>>(g, analysis.view(), hash, expanded_lib,
              reinterpret_cast<SparseClaim*>(result), saved + nodes, packed, winners, records);
        if (auto status = detail::check(cudaGetLastError(), "rebuild_winners"); !status) {
          cudaStreamSynchronize(stream);
          cudaFree(packed);
          cudaFree(saved);
          return status;
        }
        // The index copy and the packed cuts are ordinary allocations.
        const auto packed_status = detail::check(cudaFree(packed), "cudaFree");
        const auto saved_status = detail::check(cudaFree(saved), "cudaFree");
        if (!packed_status) return packed_status;
        if (!saved_status) return saved_status;
        view.records = winners == 0 ? nullptr : records;
        view.winner_by_root = selected_.data();
      }
    }
    if (resident) selected_view_ = view;
    if (selection) {
      std::uint32_t winners;
      if (auto status = detail::copy_and_wait(&winners, selected, sizeof(winners),
              cudaMemcpyDeviceToHost, stream); !status) return status;
      selection->candidates = size;
      selection->rounds = kSelectionWaves;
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

}  // namespace aig::gpu
