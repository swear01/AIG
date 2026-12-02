#include "eval/candidate.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <utility>

#include "rwr/rwr.hpp"

namespace aig {
namespace {

constexpr std::uint32_t kMffcCap = 48;
constexpr std::size_t kMaxLocal = rwr::kMaxSubgraphNodes;
constexpr NodeId kNone = 0xffffffffu;

// Read-only structural hash of the snapshot: (fanin0, fanin1) -> lowest node ID.
class StructHash {
 public:
  void build(const Aig& g) {
    std::size_t cap = 16;
    while (cap < 2 * static_cast<std::size_t>(g.num_ands())) cap <<= 1;
    mask_ = cap - 1;
    keys_.assign(cap, kEmpty);
    vals_.assign(cap, 0);
    for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) {
      const std::uint64_t key = pack(g.fanin0[id], g.fanin1[id]);
      std::size_t i = slot(key);
      while (keys_[i] != kEmpty && keys_[i] != key) i = (i + 1) & mask_;
      if (keys_[i] == kEmpty) {
        keys_[i] = key;
        vals_[i] = id;
      }
    }
  }
  NodeId find(Lit a, Lit b) const {
    const std::uint64_t key = pack(a, b);
    std::size_t i = slot(key);
    while (keys_[i] != kEmpty) {
      if (keys_[i] == key) return vals_[i];
      i = (i + 1) & mask_;
    }
    return kNone;
  }

 private:
  static constexpr std::uint64_t kEmpty = ~std::uint64_t{0};
  static std::uint64_t pack(Lit a, Lit b) {
    if (a > b) std::swap(a, b);
    return (static_cast<std::uint64_t>(a) << 32) | b;
  }
  std::size_t slot(std::uint64_t key) const {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    return static_cast<std::size_t>(key) & mask_;
  }
  std::vector<std::uint64_t> keys_;
  std::vector<NodeId> vals_;
  std::size_t mask_ = 0;
};

// State of one subgraph instantiation. Local new nodes get virtual node IDs
// num_nodes + k so a single 32-bit literal covers old and new nodes.
struct Trial {
  NodeId root = 0;
  std::int32_t num_new = 0;
  std::int32_t abort_below = 0;  // abort once mffc - num_new < abort_below
  std::int32_t mffc = 0;
  bool dead = false;
  bool root_hit = false;
  std::uint8_t n_local = 0;
  std::uint8_t n_reused = 0;
  std::array<std::array<Lit, 2>, kMaxLocal> ands{};
  std::array<std::uint32_t, kMaxLocal> local_level{};
  std::array<NodeId, kMaxLocal> reused{};
};

struct Best {
  bool valid = false;
  std::int32_t gain = 0;
  std::uint32_t level = 0;
  std::uint8_t slot = 0;
  std::uint16_t sub = 0;
  Lit out = 0;
  Trial trial;
  std::uint8_t n_leaves = 0;
  std::array<NodeId, 4> leaves{};
  std::uint8_t n_own = 0;
  std::array<NodeId, kMffcCap + 1> own{};
};

class Evaluator {
 public:
  Evaluator(const Aig& g, const Analysis& a, const CutSet& cuts,
            std::uint32_t max_depth, EvalStats& st, bool zero_gain)
      : g_(g), a_(a), cuts_(cuts), max_depth_(max_depth), st_(st), min_gain_(zero_gain ? 0 : 1),
        n_(g.num_nodes()) {}

  void run(std::vector<Candidate>& out) {
    out.clear();
    if (n_ > kMaxNodeId - kMaxLocal - 1) return;  // virtual IDs must fit
    hash_.build(g_);
    ref_ = a_.fanout;
    mffc_stamp_.assign(n_, 0);
    leaf_stamp_.assign(n_, 0);
    for (NodeId root = g_.first_and(); root < n_; ++root) {
      if (a_.fanout[root] == 0) continue;
      eval_root(root);
      if (best_.valid) out.push_back(materialize(root));
    }
  }

 private:
  std::uint32_t level_of(Lit l, const Trial& t) const {
    const NodeId id = lit_id(l);
    return id >= n_ ? t.local_level[id - n_] : a_.level[id];
  }

  // make_and of ABC's Dec_GraphToNetworkCount, see architecture.md "Gain".
  Lit make_and(Trial& t, Lit a, Lit b) {
    if (t.dead) return 0;
    if (a > b) std::swap(a, b);
    if (a == 0) return 0;
    if (a == 1) return b;
    if (a == b) return a;
    if ((a ^ 1u) == b) return 0;
    if (lit_id(b) < n_) {  // both fanins are existing nodes (b >= a)
      ++st_.hash_lookups;
      const NodeId hit = hash_.find(a, b);
      if (hit != kNone) {
        if (hit == t.root) {
          t.dead = t.root_hit = true;
          return 0;
        }
        if (mffc_stamp_[hit] == stamp_) {  // inside the MFFC: new, keep going up
          bump(t);
          return make_lit(hit);
        }
        // Outside the MFFC (any ID): free reuse. It cannot depend on the root:
        // its fanins are leaves, reused nodes or MFFC nodes, and MFFC nodes
        // only feed the MFFC.
        t.reused[t.n_reused++] = hit;
        ++st_.reused_nodes;
        return make_lit(hit);
      }
    }
    bump(t);
    const std::uint8_t k = t.n_local++;
    t.ands[k] = {a, b};
    t.local_level[k] = 1 + std::max(level_of(a, t), level_of(b, t));
    return make_lit(n_ + k);
  }

  static void bump(Trial& t) {
    ++t.num_new;
    if (t.mffc - t.num_new < t.abort_below) t.dead = true;
  }

  // Dereferences from `root` stopping at the cut leaves; fills mffc_.
  bool compute_mffc(NodeId root, const Cut& cut) {
    ++stamp_;
    if (stamp_ == 0) {  // wrapped: stale stamps could alias
      std::fill(mffc_stamp_.begin(), mffc_stamp_.end(), 0);
      std::fill(leaf_stamp_.begin(), leaf_stamp_.end(), 0);
      stamp_ = 1;
    }
    for (std::uint8_t i = 0; i < cut.size; ++i) leaf_stamp_[cut.leaves[i]] = stamp_;
    mffc_[0] = root;
    mffc_stamp_[root] = stamp_;
    std::uint32_t count = 1, log_n = 0;
    bool over = false;
    for (std::uint32_t i = 0; i < count && !over; ++i) {
      const NodeId node = mffc_[i];
      for (const Lit fl : {g_.fanin0[node], g_.fanin1[node]}) {
        const NodeId f = lit_id(fl);
        if (!g_.is_and(f) || leaf_stamp_[f] == stamp_) continue;
        --ref_[f];
        log_[log_n++] = f;
        if (ref_[f] == 0) {
          if (count == kMffcCap) {
            over = true;
            break;
          }
          mffc_stamp_[f] = stamp_;
          mffc_[count++] = f;
        }
      }
    }
    for (std::uint32_t i = 0; i < log_n; ++i) ++ref_[log_[i]];
    mffc_n_ = count;
    return !over;
  }

  void eval_root(NodeId root) {
    ++st_.roots;
    best_.valid = false;
    const std::int64_t req =
        static_cast<std::int64_t>(max_depth_) + 1 - a_.rev_level[root];
    const std::span<const Cut> cs = cuts_.of(root);
    for (std::size_t slot = 0; slot < cs.size(); ++slot) {
      const Cut& cut = cs[slot];
      ++st_.cuts_seen;
      if (cut.size == 1 && cut.leaves[0] == root) {
        ++st_.skipped_trivial_cut;
        continue;
      }
      std::span<const rwr::Subgraph> subs;
      rwr::NpnInfo info{};
      if (cut.size >= 2) {
        info = rwr::npn_lookup(cut.truth);
        subs = rwr::class_subgraphs(info.cls);
        if (subs.empty()) {
          ++st_.skipped_no_subgraph;
          continue;
        }
      } else if (cut.size == 0 ? (cut.truth != 0 && cut.truth != 0xFFFF)
                               : (cut.truth != 0xAAAA && cut.truth != 0x5555)) {
        continue;  // malformed truth table for a 0/1-leaf cut
      }
      int ones = 0;
      for (std::uint8_t i = 0; i < cut.size; ++i) ones += a_.fanout[cut.leaves[i]] == 1;
      if (ones > 2) {
        ++st_.skipped_fanout1_leaves;
        continue;
      }
      if (!compute_mffc(root, cut)) {
        ++(cut.size < 2 ? st_.skipped_mffc_cap_small_cut : st_.skipped_mffc_cap);
        continue;
      }
      const std::int32_t mffc = static_cast<std::int32_t>(mffc_n_);
      if (best_.valid && mffc < best_.gain) continue;

      Trial& t = trial_;
      if (cut.size < 2) {
        t = Trial{};
        t.root = root;
        t.mffc = mffc;
        const Lit out = cut.size == 0 ? (cut.truth == 0xFFFF ? kLitTrue : kLitFalse)
                                      : make_lit(cut.leaves[0], cut.truth == 0x5555);
        consider(t, out, req, static_cast<std::uint8_t>(slot), 0, cut);
        continue;
      }
      std::array<Lit, 4> leaf_lits{};
      for (std::uint8_t i = 0; i < cut.size; ++i) leaf_lits[i] = make_lit(cut.leaves[i]);
      const std::array<Lit, 4> inputs = rwr::canonical_inputs(
          rwr::permutation(info.perm), info.phase, leaf_lits);
      for (std::size_t s = 0; s < subs.size(); ++s) {
        ++st_.subgraphs_tried;
        t = Trial{};
        t.root = root;
        t.mffc = mffc;
        t.abort_below = std::max<std::int32_t>(min_gain_, best_.valid ? best_.gain : min_gain_);
        const Lit out = rwr::instantiate(
            subs[s], info.phase, inputs,
            [&](Lit x, Lit y) { return make_and(t, x, y); });
        if (t.dead) {
          if (t.root_hit) ++st_.discarded_root_hit;
          else ++(t.mffc - t.num_new < min_gain_ ? st_.rejected_gain : st_.pruned_not_better);
          continue;
        }
        consider(t, out, req, static_cast<std::uint8_t>(slot),
                 static_cast<std::uint16_t>(s), cut);
      }
    }
  }

  void consider(const Trial& t, Lit out, std::int64_t req, std::uint8_t slot,
                std::uint16_t sub, const Cut& cut) {
    const std::int32_t gain = t.mffc - t.num_new;
    if (gain < min_gain_) {
      ++st_.rejected_gain;
      return;
    }
    const std::uint32_t level = level_of(out, t);
    if (static_cast<std::int64_t>(level) > req) {
      ++st_.rejected_depth;
      return;
    }
    if (best_.valid && (gain < best_.gain || (gain == best_.gain && level >= best_.level))) {
      ++st_.pruned_not_better;
      return;
    }
    best_.valid = true;
    best_.gain = gain;
    best_.level = level;
    best_.slot = slot;
    best_.sub = sub;
    best_.out = out;
    best_.trial = t;
    best_.n_leaves = cut.size;
    best_.leaves = cut.leaves;
    best_.n_own = static_cast<std::uint8_t>(mffc_n_);
    std::copy_n(mffc_.begin(), mffc_n_, best_.own.begin());
  }

  RepRef to_ref(Lit l) const {
    const NodeId id = lit_id(l);
    return id >= n_ ? RepRef::local(id - n_, lit_is_complement(l)) : RepRef::old_lit(l);
  }

  Candidate materialize(NodeId root) {
    const Best& b = best_;
    Candidate c;
    c.root = root;
    c.gain = b.gain;
    c.new_level = b.level;
    c.cut_slot = b.slot;
    c.subgraph = b.sub;
    c.rep.roots = {root};
    c.rep.ands.reserve(b.trial.n_local);
    for (std::uint8_t k = 0; k < b.trial.n_local; ++k)
      c.rep.ands.push_back({to_ref(b.trial.ands[k][0]), to_ref(b.trial.ands[k][1])});
    c.rep.outputs = {to_ref(b.out)};
    c.own.assign(b.own.begin(), b.own.begin() + b.n_own);
    std::sort(c.own.begin(), c.own.end());
    c.prot.reserve(b.n_leaves + b.trial.n_reused);
    c.prot.insert(c.prot.end(), b.leaves.begin(), b.leaves.begin() + b.n_leaves);
    c.prot.insert(c.prot.end(), b.trial.reused.begin(),
                  b.trial.reused.begin() + b.trial.n_reused);
    std::sort(c.prot.begin(), c.prot.end());
    c.prot.erase(std::unique(c.prot.begin(), c.prot.end()), c.prot.end());
    ++st_.candidates;
    st_.total_gain += static_cast<std::uint64_t>(b.gain);
    return c;
  }

  const Aig& g_;
  const Analysis& a_;
  const CutSet& cuts_;
  std::uint32_t max_depth_;
  EvalStats& st_;
  std::int32_t min_gain_;
  std::uint32_t n_;

  StructHash hash_;
  std::vector<std::uint32_t> ref_;
  std::vector<std::uint32_t> mffc_stamp_, leaf_stamp_;
  std::uint32_t stamp_ = 0;
  std::array<NodeId, kMffcCap + 1> mffc_{};
  std::array<NodeId, 2 * (kMffcCap + 1)> log_{};
  std::uint32_t mffc_n_ = 0;
  Trial trial_;
  Best best_;
};

}  // namespace

void evaluate(const Aig& g, const Analysis& a, const CutSet& cuts,
              std::uint32_t max_depth, std::vector<Candidate>& out,
              EvalStats& st, bool zero_gain) {
  st = EvalStats{};
  Evaluator(g, a, cuts, max_depth, st, zero_gain).run(out);
}

}  // namespace aig
