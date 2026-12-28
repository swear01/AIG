#pragma once

#include <cstdint>

#include "aig/aig.hpp"
#include "aig/dont_care.hpp"
#include "refactor/factor.hpp"
#include "refactor/options.hpp"

#ifdef __CUDACC__
#define AIG_RF_HD __host__ __device__
#else
#define AIG_RF_HD
#endif

namespace aig::refactor_detail {

inline constexpr unsigned kMaxWindow = 48;
static_assert(kMaxWindow <= 64);

struct View {
  const Lit* fanin0;
  const Lit* fanin1;
  const std::uint32_t* fanout;
  const std::uint32_t* level;
  const std::uint32_t* rev_level;
  NodeId first_and;
  NodeId num_nodes;
  // A follow-up round of a device pass: IDs are no longer topological but levels still
  // fall along every edge, there are no reverse levels, and a replacement needs positive
  // gain and a level no higher than its root.
  bool follow_up = false;
  // Leaf bound of the support window that proves which assignments of a cut's leaves can
  // occur; 0 factors the exact function.
  unsigned dc_support = 0;

  // Whether a precedes b in a topological order.
  AIG_RF_HD bool before(NodeId a, NodeId b) const {
    if (!follow_up) return a < b;
    return level[a] != level[b] ? level[a] < level[b] : a < b;
  }
};

template <unsigned LocalCapacity>
struct PackedReplacement {
  static_assert(LocalCapacity > 0 && LocalCapacity <= kMaxWindow);
  static constexpr unsigned kCapacity = LocalCapacity;

  NodeId root;
  std::uint32_t gain;
  std::uint32_t new_level;
  unsigned n_own;
  unsigned n_prot;
  unsigned n_local;
  bool timing;
  NodeId own[kMaxWindow];
  NodeId prot[kMaxWindow + kMaxLeaves];
  Lit ands[LocalCapacity][2];
  Lit output;
};

using Packed = PackedReplacement<kMaxWindow>;

// A PackedReplacement whose arrays lie Stride elements apart; its counts stay in the frame.
template <unsigned LocalCapacity, unsigned Stride>
struct ReplacementView {
  static constexpr unsigned kCapacity = LocalCapacity;

  NodeId root;
  std::uint32_t gain;
  std::uint32_t new_level;
  unsigned n_own;
  unsigned n_prot;
  unsigned n_local;
  bool timing;
  Ptr<NodeId, Stride> own;
  Ptr<NodeId, Stride> prot;
  Ptr<Lit[2], Stride> ands;
  Lit output;
};

struct Window {
  NodeId nodes[kMaxWindow];
  // Each byte encodes a fanin index and its phase. Slot kMaxWindow holds zero.
  std::uint16_t fanins[kMaxWindow];
  std::uint8_t leaves[kMaxLeaves];
  std::uint8_t missing[kMaxLeaves];  // Zero, one or two fanins outside the window.
  // Uses of each leaf outside the window; only kept up to date by grow_mffc().
  unsigned refs[kMaxLeaves];
  // A clear bit rules out a node; collisions still need the full ID check.
  std::uint32_t present = 0;
  unsigned n_nodes = 0;
  unsigned n_leaves = 0;
  bool mffc = false;

  AIG_RF_HD unsigned find(NodeId id) const {
    if (!(present & (1u << (id & 31)))) return n_nodes;
    unsigned i = 0;
    while (i < n_nodes && nodes[i] != id) ++i;
    return i;
  }

  AIG_RF_HD unsigned add_leaf(const View& g, NodeId id) {
    if (id == 0) return kMaxWindow;
    if (const unsigned at = find(id); at < n_nodes) {
      if (mffc) {
        for (unsigned i = 0; i < n_leaves; ++i) {
          if (leaves[i] == at) --refs[i];
        }
      }
      return at;
    }
    for (unsigned i = 0; i < n_leaves; ++i) {
      const NodeId leaf = nodes[leaves[i]];
      missing[i] -= unsigned((g.fanin0[leaf] >> 1) == id)
                  + unsigned((g.fanin1[leaf] >> 1) == id);
    }
    const NodeId a = g.fanin0[id] >> 1;
    const NodeId b = g.fanin1[id] >> 1;
    missing[n_leaves] = unsigned(a && find(a) == n_nodes) + unsigned(b && find(b) == n_nodes);
    refs[n_leaves] = g.fanout[id] - 1;
    leaves[n_leaves++] = n_nodes;
    present |= 1u << (id & 31);
    nodes[n_nodes] = id;
    return n_nodes++;
  }

  AIG_RF_HD void expand(const View& g, unsigned i) {
    const auto id = nodes[i];
    const Lit a = g.fanin0[id], b = g.fanin1[id];
    const auto left = (add_leaf(g, a >> 1) << 1) | (a & 1u);
    const auto right = (add_leaf(g, b >> 1) << 1) | (b & 1u);
    fanins[i] = static_cast<std::uint16_t>(left | (right << 8));
  }

  AIG_RF_HD void start(const View& g, NodeId root) {
    present = 1u << (root & 31);
    nodes[n_nodes++] = root;
    expand(g, 0);
  }

  // Reconvergence-driven cut over the root's MFFC only: a leaf is expanded when every use of
  // it lies inside the window.
  AIG_RF_HD void grow_mffc(const View& g, unsigned max_leaves) {
    mffc = true;
    for (;;) {
      unsigned best = n_leaves;
      unsigned cost = 3;
      NodeId best_id = 0;
      for (unsigned i = 0; i < n_leaves; ++i) {
        const NodeId id = nodes[leaves[i]];
        if (id < g.first_and || refs[i] != 0) continue;
        const unsigned extra = missing[i];
        if (extra < cost || (extra == cost && g.level[id] > g.level[best_id])) {
          cost = extra;
          best = i;
          best_id = id;
        }
        if (cost == 0) break;
      }
      if (best == n_leaves || n_leaves - 1 + cost > max_leaves || n_nodes + cost > kMaxWindow)
        return;
      const auto index = leaves[best];
      leaves[best] = leaves[--n_leaves];
      missing[best] = missing[n_leaves];
      refs[best] = refs[n_leaves];
      expand(g, index);
    }
  }

  AIG_RF_HD void grow(const View& g, unsigned max_leaves) {
    for (;;) {
      unsigned best = n_leaves;
      unsigned cost = 3;
      NodeId best_id = 0;
      for (unsigned i = 0; i < n_leaves; ++i) {
        const NodeId id = nodes[leaves[i]];
        if (id < g.first_and) continue;
        const unsigned extra = missing[i];
        if (extra == 2 && g.fanout[id] > 2) continue;
        if (extra < cost || (extra == cost && g.level[id] > g.level[best_id])) {
          cost = extra;
          best = i;
          best_id = id;
        }
      }
      if (best == n_leaves || n_leaves - 1 + cost > max_leaves ||
          n_nodes + cost > kMaxWindow) return;
      const auto index = leaves[best];
      leaves[best] = leaves[--n_leaves];
      missing[best] = missing[n_leaves];
      expand(g, index);
    }
  }
};

struct Cone {
  std::uint8_t order[kMaxWindow];
  unsigned n_internal = 0;

  AIG_RF_HD Cone(const View& g, const Window& w) {
    std::uint64_t leaves = 0;
    for (unsigned i = 0; i < w.n_leaves; ++i) leaves |= std::uint64_t{1} << w.leaves[i];
    for (unsigned i = 0; i < w.n_nodes; ++i) {
      if ((leaves >> i) & 1u) continue;
      unsigned pos = n_internal++;
      while (pos > 0 && g.before(w.nodes[i], w.nodes[order[pos - 1]])) {
        order[pos] = order[pos - 1];
        --pos;
      }
      order[pos] = i;
    }
  }

  template <class Replacement>
  AIG_RF_HD void own(const View& g, const Window& w, Replacement& out,
                     bool* covered = nullptr) const {
    std::uint8_t incoming[kMaxWindow];
    for (unsigned i = 0; i < w.n_nodes; ++i) incoming[i] = 0;
    out.n_own = 0;
    // All references from the deleted portion are known when visiting a
    // node, because its users come first in reverse topological order.
    for (unsigned i = n_internal; i-- > 0;) {
      const unsigned slot = order[i];
      const NodeId id = w.nodes[slot];
      if (slot != 0 && incoming[slot] != g.fanout[id]) continue;
      out.own[out.n_own++] = id;
      const unsigned pair = w.fanins[slot];
      const auto left = (pair >> 1) & 0x7f;
      const auto right = pair >> 9;
      if (left < w.n_nodes) ++incoming[left];
      if (right < w.n_nodes) ++incoming[right];
    }
    if (covered) {
      // A leaf whose every use lies in the deleted portion belongs to the MFFC; with none,
      // the window already holds all of it.
      bool open = false;
      for (unsigned i = 0; i < w.n_leaves; ++i) {
        const NodeId id = w.nodes[w.leaves[i]];
        if (id >= g.first_and && incoming[w.leaves[i]] == g.fanout[id]) open = true;
      }
      *covered = !open;
    }
  }

  // value holds kMaxWindow + 1 words of scratch.
  template <class Result, class Value>
  AIG_RF_HD void truth(const Window& w, Result result, Value value) const {
    constexpr std::uint64_t patterns[] = {
        0xaaaaaaaaaaaaaaaaULL, 0xccccccccccccccccULL, 0xf0f0f0f0f0f0f0f0ULL,
        0xff00ff00ff00ff00ULL, 0xffff0000ffff0000ULL, 0xffffffff00000000ULL,
    };
    const unsigned words = w.n_leaves <= 6 ? 1 : 1u << (w.n_leaves - 6);
    for (unsigned word = 0; word < words; ++word) {
      value[kMaxWindow] = 0;  // the constant is outside the window
      for (unsigned var = 0; var < w.n_leaves; ++var) {
        value[w.leaves[var]] = var < 6 ? patterns[var]
            : std::uint64_t{0} - ((word >> (var - 6)) & 1u);
      }
      for (unsigned i = 0; i < n_internal; ++i) {
        const unsigned slot = order[i];
        const unsigned pair = w.fanins[slot];
        const auto a = value[(pair >> 1) & 0x7f] ^ (std::uint64_t{0} - (pair & 1u));
        const auto b = value[pair >> 9] ^ (std::uint64_t{0} - ((pair >> 8) & 1u));
        value[slot] = a & b;
      }
      result[word] = value[0];
    }
  }
};

// The large arrays evaluate_root works in. Device kernels hold one per launched thread in a
// device buffer: a kernel that keeps them in its frame makes the CUDA runtime reserve that
// frame for every thread the device can hold. The window and cone stay in the frame, where
// the compiler knows their fields cannot alias the graph.
// With Dc, also the care set and the interval of the don't-care factoring (dcrefactor). Plain
// refactor kernels leave them out, so their scratch does not grow.
template <unsigned Words, bool Dc>
struct DcWorkspace {};
template <unsigned Words>
struct DcWorkspace<Words, true> {
  sop::Word care[Words], on[Words], allowed[Words];
  dc_detail::SupportScratch support;
};

template <unsigned LocalCapacity, unsigned Words = kMaxWords, bool Dc = false>
struct Workspace : DcWorkspace<Words, Dc> {
  static constexpr unsigned kCapacity = LocalCapacity;
  static constexpr unsigned kWords = Words;
  static constexpr bool kDc = Dc;
  PackedReplacement<LocalCapacity> trial;
  std::uint64_t value[kMaxWindow + 1];
  sop::Word truth[Words], base[Words];
  sop::FactorScratch<Words> factor;
  std::uint32_t levels[LocalCapacity];
  unsigned remap[LocalCapacity];
};

// A Workspace without don't-cares whose arrays lie Stride elements apart.
template <unsigned LocalCapacity, unsigned Words, unsigned Stride>
struct WorkspaceView {
  static constexpr unsigned kCapacity = LocalCapacity;
  static constexpr unsigned kWords = Words;
  static constexpr bool kDc = false;
  ReplacementView<LocalCapacity, Stride> trial;
  Ptr<std::uint64_t, Stride> value;
  Ptr<sop::Word, Stride> truth, base;
  sop::FactorView<Stride> factor;
  Ptr<std::uint32_t, Stride> levels;
  Ptr<unsigned, Stride> remap;
};

template <class Lookup, class Replacement, class Levels, class Remap>
class Builder {
 public:
  // levels and remap each hold Replacement::kCapacity entries.
  AIG_RF_HD Builder(const View& g, const Window& w, Lookup lookup, Replacement& packed,
                    unsigned budget, Levels levels, Remap remap)
      : g_(g), w_(w), lookup_(lookup), packed_(packed), budget_(budget), levels_(levels),
        remap_(remap) {
    packed_.n_local = 0;
    packed_.n_prot = 0;
  }

  AIG_RF_HD Lit leaf(unsigned index, bool complement) const {
    return (w_.nodes[w_.leaves[index]] << 1) | unsigned(complement);
  }

  AIG_RF_HD Lit and_lit(Lit a, Lit b) {
    if (a == kLitInvalid || b == kLitInvalid) return kLitInvalid;
    if (a > b) {
      const Lit tmp = a;
      a = b;
      b = tmp;
    }
    if (a == 0 || (a ^ 1u) == b) return 0;
    if (a == 1 || a == b) return b;
    if ((b >> 1) < g_.num_nodes) {
      const NodeId hit = lookup_(a, b);
      if (hit == packed_.root) return kLitInvalid;
      // Keeping old references below the root makes every batch acyclic.
      if (below_root(hit) && !owns(hit)) return hit << 1;
    }
    // A clear bit rules out an existing local AND. On collisions the
    // full pair still decides whether to reuse a gate.
    const auto bit = 1u << ((a ^ (b >> 1)) & 31u);
    if (local_pairs_ & bit) {
      for (unsigned i = 0; i < packed_.n_local; ++i) {
        if (packed_.ands[i][0] == a && packed_.ands[i][1] == b)
          return (g_.num_nodes + i) << 1;
      }
    }
    if (packed_.n_local == budget_) return kLitInvalid;
    local_pairs_ |= bit;
    const unsigned i = packed_.n_local++;
    packed_.ands[i][0] = a;
    packed_.ands[i][1] = b;
    const auto left_level = level(a), right_level = level(b);
    levels_[i] = 1 + (left_level < right_level ? right_level : left_level);
    return (g_.num_nodes + i) << 1;
  }

  // Lookup only: true when a & b is an old node that and_lit would return without adding
  // one, and reports that node's level.
  AIG_RF_HD bool existing_level(Lit a, Lit b, std::uint32_t& out) const {
    if (a > b) {
      const Lit tmp = a;
      a = b;
      b = tmp;
    }
    if (a < 2 || (a >> 1) == (b >> 1) || (b >> 1) >= g_.num_nodes) return false;
    const NodeId hit = lookup_(a, b);
    if (!below_root(hit) || owns(hit)) return false;
    out = g_.level[hit];
    return true;
  }

  AIG_RF_HD std::uint32_t level(Lit lit) const {
    const NodeId id = lit >> 1;
    return id < g_.num_nodes ? g_.level[id] : levels_[id - g_.num_nodes];
  }

  AIG_RF_HD void finish(Lit output) {
    packed_.n_prot = 0;
    for (unsigned i = 0; i < w_.n_leaves; ++i) {
      const NodeId id = w_.nodes[w_.leaves[i]];
      if (id >= g_.first_and) protect(id);
    }
    std::uint64_t live = 0;
    mark(output, live);
    for (unsigned i = packed_.n_local; i-- > 0;) {
      if ((live >> i) & 1u) {
        mark(packed_.ands[i][0], live);
        mark(packed_.ands[i][1], live);
      }
    }
    const Remap remap = remap_;
    unsigned size = 0;
    for (unsigned i = 0; i < packed_.n_local; ++i) {
      if (((live >> i) & 1u) == 0) continue;
      remap[i] = size;
      packed_.ands[size][0] = translate(packed_.ands[i][0], remap);
      packed_.ands[size][1] = translate(packed_.ands[i][1], remap);
      ++size;
    }
    packed_.output = translate(output, remap);
    packed_.n_local = size;
  }

 private:
  AIG_RF_HD void mark(Lit lit, std::uint64_t& live) {
    const NodeId id = lit >> 1;
    if (id >= g_.num_nodes) live |= std::uint64_t{1} << (id - g_.num_nodes);
    else if (id >= g_.first_and) protect(id);
  }

  AIG_RF_HD Lit translate(Lit lit, Remap remap) const {
    const NodeId id = lit >> 1;
    return id < g_.num_nodes ? lit : ((g_.num_nodes + remap[id - g_.num_nodes]) << 1) | (lit & 1u);
  }

  // A lookup miss is the all-ones ID. In a follow-up round only a strictly lower level
  // keeps the reference acyclic.
  AIG_RF_HD bool below_root(NodeId hit) const {
    if (!g_.follow_up) return hit < packed_.root;
    return hit < g_.num_nodes && g_.level[hit] < g_.level[packed_.root];
  }

  AIG_RF_HD bool owns(NodeId id) const {
    for (unsigned i = 0; i < packed_.n_own; ++i) {
      if (packed_.own[i] == id) return true;
    }
    return false;
  }

  AIG_RF_HD void protect(NodeId id) {
    for (unsigned i = 0; i < packed_.n_prot; ++i) {
      if (packed_.prot[i] == id) return;
    }
    packed_.prot[packed_.n_prot++] = id;
  }

  const View& g_;
  const Window& w_;
  Lookup lookup_;
  Replacement& packed_;
  unsigned budget_;
  std::uint32_t local_pairs_ = 0;
  Levels levels_;
  Remap remap_;
};

// ws is a Workspace or a WorkspaceView, and out a PackedReplacement or ReplacementView, of the
// same capacity.
template <class Lookup, class Out, class Ws>
AIG_RF_HD bool evaluate_window(const View& g, const Window& window, Ws& ws, NodeId root,
                               std::uint32_t max_depth, bool zero_gain, unsigned max_local,
                               Lookup lookup, Out& out, bool found, bool* covered = nullptr) {
  constexpr unsigned LocalCapacity = Ws::kCapacity;
  constexpr unsigned Words = Ws::kWords;
  constexpr bool Dc = Ws::kDc;
  static_assert(Out::kCapacity == LocalCapacity);
  // A cone of one AND has no smaller exact form, but don't-cares can make it a literal.
  if (window.n_nodes <= 1 + window.n_leaves && !Dc) return found;
  const Cone cone(g, window);
  auto& trial = ws.trial;
  trial.root = root;
  cone.own(g, window, trial, covered);
#ifdef __CUDA_ARCH__
  // Keep timing-only edits inside the removable cone to preserve shared interiors.
  const bool timing = !g.follow_up && trial.n_own == cone.n_internal;
#else
  constexpr bool timing = false;
#endif
  const unsigned min_gain = found ? out.gain : unsigned(!zero_gain && !timing);
  if (trial.n_own < min_gain) return found;
  unsigned budget = trial.n_own - min_gain;
  if (budget > max_local) budget = max_local;
  if (budget > LocalCapacity) budget = LocalCapacity;

  static_assert(Words <= kMaxWords);
  // Callers bound the window by max_leaves; keep release builds from overrunning truth[].
  if (window.n_leaves > 6 && (1u << (window.n_leaves - 6)) > Words) return found;
  const auto truth = ws.truth;
  cone.truth(window, truth, ws.value);
  const unsigned affine = window.n_leaves > 3 ? sop::affine_support(truth, window.n_leaves) : 0;
  const auto reduced = affine_base(truth, window.n_leaves, affine, ws.base);
  bool dc = false;
  if constexpr (Dc) {
    static_assert(kMaxLeaves <= dc_detail::kMaxCut);
    NodeId* cut = ws.support.cut;
    for (unsigned i = 0; i < window.n_leaves; ++i) cut[i] = window.nodes[window.leaves[i]];
    dc = dc_detail::satisfiable_rows(g, cut, window.n_leaves, g.dc_support, ws.care, ws.support);
  }
  for (unsigned mode = 0; mode < (dc ? 4u : 2u); ++mode) {
    const unsigned polarity = mode & 1u;
    Builder builder(g, window, lookup, trial, budget, ws.levels, ws.remap);
    Lit output;
    if constexpr (Dc) {
      // One factoring call site for the exact and the don't-care modes keeps a single copy
      // of the ISOP and factoring frames in the kernel.
      const bool exact = mode < 2;
      const unsigned truth_words = window.n_leaves <= 6 ? 1 : 1u << (window.n_leaves - 6);
      const auto flip = std::uint64_t{0} - polarity;
      for (unsigned i = 0; i < truth_words; ++i) {
        const auto f = (exact ? reduced[i] : truth[i]) ^ flip;
        ws.on[i] = exact ? f : f & ws.care[i];
        ws.allowed[i] = exact ? f : f | ~ws.care[i];
      }
      output = factor_interval(ws.on, ws.allowed, window.n_leaves, builder, ws.factor);
      if (output != kLitInvalid) {
        output = sop::combine_affine(builder, output ^ polarity, exact ? affine : 0u);
      }
    } else {
      output = factor_truth(reduced, window.n_leaves, affine, polarity != 0, builder, ws.factor);
    }
    if (output == kLitInvalid) continue;
    const auto level = builder.level(output);
    if (g.follow_up ? level > g.level[root]
                    : std::uint64_t{level} + g.rev_level[root] > std::uint64_t{max_depth} + 1)
      continue;
    builder.finish(output);
    const unsigned gain = trial.n_own - trial.n_local;
    if (gain == 0 && !zero_gain && (!timing || level >= g.level[root])) continue;
    if (found && gain < out.gain) continue;
    if (found && gain == out.gain) {
      const bool wider_timing = timing && gain == 0 && level < g.level[root] && trial.n_own > out.n_own;
      if (level > out.new_level || (level == out.new_level && !wider_timing)) continue;
    }
    budget = trial.n_local;
    out.root = root;
    out.gain = gain;
    out.new_level = level;
    out.n_own = trial.n_own;
    out.n_prot = trial.n_prot;
    out.n_local = trial.n_local;
    out.timing = timing && gain == 0 && level < g.level[root];
    out.output = trial.output;
    for (unsigned i = 0; i < out.n_own; ++i) out.own[i] = trial.own[i];
    for (unsigned i = 0; i < out.n_prot; ++i) out.prot[i] = trial.prot[i];
    for (unsigned i = 0; i < out.n_local; ++i) {
      out.ands[i][0] = trial.ands[i][0];
      out.ands[i][1] = trial.ands[i][1];
    }
    found = true;
    if (budget == 0) break;
  }
  return found;
}

// Words bounds the truth-table storage: callers with max_leaves <= 10 use 16 to keep
// the GPU stack frame small.
template <class Lookup, class Out, class Ws>
AIG_RF_HD bool evaluate_root(const View& g, NodeId root, unsigned max_leaves,
                             std::uint32_t max_depth, bool zero_gain, unsigned max_local,
                             Lookup lookup, Out& out, Ws& ws,
                             unsigned first_cut_leaves = kRefactorFirstCutLeaves,
                             bool mffc_cut = false) {
  if (g.fanout[root] == 0) return false;
  Window window;
  window.mffc = mffc_cut;
  window.start(g, root);
  bool found = false;
  // Share the large ISOP and factoring code across both cuts and the MFFC path.
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
  for (unsigned pass = 0; pass < 2; ++pass) {
    const bool widen = !mffc_cut && pass == 0 && first_cut_leaves < max_leaves;
    const unsigned size = window.n_nodes - window.n_leaves;
    if (mffc_cut) window.grow_mffc(g, max_leaves);
    else window.grow(g, widen ? first_cut_leaves : max_leaves);
    if (pass != 0 && window.n_nodes - window.n_leaves == size) break;
    bool covered = false;
    found = evaluate_window(g, window, ws, root, max_depth, zero_gain, max_local, lookup,
                            out, found, widen ? &covered : nullptr);
    // A wider cut cannot own more nodes once the window holds the whole MFFC.
    if (!widen || covered) break;
  }
  return found;
}

}  // namespace aig::refactor_detail

#undef AIG_RF_HD
