#include "eval/candidate.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <exception>
#include <iterator>
#include <utility>

#include "analysis/cpu_executor.hpp"
#include "eval/factor.hpp"
#include "rwr/rwr.hpp"

namespace aig {
namespace {

constexpr std::uint32_t kMffcCap = 48;
constexpr std::uint32_t kRootsPerWorker = 1024;
constexpr std::size_t kCandidateBatch = 16;
constexpr std::size_t kMaxLocal = rwr::kMaxSubgraphNodes;
constexpr NodeId kNone = 0xffffffffu;

// One mark per old node. The upper bits identify the cut and the lower bits
// store remaining fanout, with zero for MFFC members and a sentinel for leaves.
class MffcRefs {
 public:
  explicit MffcRefs(NodeId n) : marks_(n, 0) {}

  void start_cut() {
    stamp_ += kStampStep;
    if (stamp_ == 0) {
      std::fill(marks_.begin(), marks_.end(), 0);
      stamp_ = kStampStep;
    }
  }

  void mark_leaf(NodeId id) { marks_[id] = stamp_ + kLeaf; }
  bool contains(NodeId id) const { return marks_[id] == stamp_; }

  bool dereference(NodeId id, const Analysis& a) {
    auto& mark = marks_[id];
    if (mark == stamp_ + kLeaf) return false;
    if (mark < stamp_) {
      const auto fanout = a.fanout[id];
      // Even a full MFFC visits at most two fanins per included node.
      if (fanout > 2 * kMffcCap) return false;
      mark = stamp_ + fanout;
    }
    return --mark == stamp_;
  }

 private:
  static constexpr std::uint32_t kStampStep = 1u << 7;
  static constexpr std::uint32_t kLeaf = kStampStep - 1;
  static_assert(2 * kMffcCap < kLeaf);

  std::vector<std::uint32_t> marks_;
  std::uint32_t stamp_ = 0;
};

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

  void reset(NodeId new_root, std::int32_t new_mffc, std::int32_t new_abort_below) {
    root = new_root;
    mffc = new_mffc;
    abort_below = new_abort_below;
    num_new = 0;
    dead = root_hit = false;
    n_local = n_reused = 0;
  }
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
            std::uint32_t max_depth, const StructHash& hash, std::int32_t min_gain)
      : g_(g), a_(a), cuts_(cuts), max_depth_(max_depth), min_gain_(min_gain), n_(g.num_nodes()), hash_(hash),
        refs_(n_) {}

  EvalStats run(NodeId first, NodeId end, std::vector<Candidate>& out) {
    // Only the output candidates own vectors. Finish a batch of root searches
    // before allocating any of those vectors.
    std::array<Best, kCandidateBatch> pending;
    for (NodeId root = first; root < end;) {
      std::size_t count = 0;
      for (; root < end && count < pending.size(); ++root) {
        if (a_.fanout[root] == 0) continue;
        eval_root(root);
        if (best_.valid) pending[count++] = best_;
      }
      for (std::size_t i = 0; i < count; ++i) out.push_back(materialize(pending[i]));
    }
    return st_;
  }

 private:
  std::uint32_t level_of(Lit l, const Trial& t) const {
    const NodeId id = lit_id(l);
    return id >= n_ ? t.local_level[id - n_] : a_.level[id];
  }

  // make_and of ABC's Dec_GraphToNetworkCount, see architecture.md "Gain".
  Lit make_and(Trial& t, Lit a, Lit b) {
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
        if (mffc_n_ > 1 && refs_.contains(hit)) {  // inside the MFFC: new, keep going up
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
    if (t.dead) return 0;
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
    refs_.start_cut();
    for (std::uint8_t i = 0; i < cut.size; ++i) {
      if (g_.is_and(cut.leaves[i])) refs_.mark_leaf(cut.leaves[i]);
    }
    mffc_[0] = root;
    std::uint32_t count = 1;
    bool over = false;
    for (std::uint32_t i = 0; i < count && !over; ++i) {
      const NodeId node = mffc_[i];
      for (const Lit fl : {g_.fanin0[node], g_.fanin1[node]}) {
        const NodeId f = lit_id(fl);
        if (!g_.is_and(f)) continue;
        if (refs_.dereference(f, a_)) {
          if (count == kMffcCap) {
            over = true;
            break;
          }
          mffc_[count++] = f;
        }
      }
    }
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
        t.reset(root, mffc, min_gain_);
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
        t.reset(root, mffc, best_.valid ? best_.gain : min_gain_);
        const Lit out = rwr::instantiate(
            subs[s], info.phase, inputs,
            [&](Lit x, Lit y) { return make_and(t, x, y); }, [&] { return t.dead; });
        if (t.dead) {
          if (t.root_hit) ++st_.discarded_root_hit;
          else ++(t.mffc - t.num_new < min_gain_ ? st_.rejected_gain : st_.pruned_not_better);
          continue;
        }
        consider(t, out, req, static_cast<std::uint8_t>(slot),
                 static_cast<std::uint16_t>(s), cut);
      }
    }
    if (min_gain_ == 0 && (!best_.valid || best_.gain <= kProductFactoringGain))
      eval_product_factoring(root, req);
  }

  void eval_product_factoring(NodeId root, std::int64_t req) {
    ProductFactoring factor{};
    auto lookup = [&](Lit x, Lit y) {
      ++st_.hash_lookups;
      return hash_.find(x, y);
    };
    if (!find_product_factoring(g_.fanin0.data(), g_.fanin1.data(),
                                a_.fanout.data(), g_.first_and(), root, lookup, factor))
      return;

    Trial& t = trial_;
    t.reset(root, 3, min_gain_);
    t.num_new = 1;
    t.n_local = 1;
    t.n_reused = 2;
    t.ands[0] = {factor.common, factor.alternatives};
    t.local_level[0] = 1 + std::max(level_of(factor.common, t),
                                    level_of(factor.alternatives, t));
    t.reused[0] = lit_id(factor.common);
    t.reused[1] = lit_id(factor.alternatives);
    st_.reused_nodes += 2;
    mffc_[0] = root;
    mffc_[1] = factor.left;
    mffc_[2] = factor.right;
    mffc_n_ = 3;
    consider(t, make_lit(n_, true), req, kProductFactoringSlot, 0, {});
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

  Candidate materialize(const Best& b) {
    const NodeId root = b.trial.root;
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
  std::int32_t min_gain_;
  EvalStats st_;
  std::uint32_t n_;

  const StructHash& hash_;
  MffcRefs refs_;
  std::array<NodeId, kMffcCap + 1> mffc_{};
  std::uint32_t mffc_n_ = 0;
  Trial trial_;
  Best best_;
};

void add_stats(EvalStats& total, const EvalStats& part) {
  total.roots += part.roots;
  total.cuts_seen += part.cuts_seen;
  total.skipped_trivial_cut += part.skipped_trivial_cut;
  total.skipped_fanout1_leaves += part.skipped_fanout1_leaves;
  total.skipped_mffc_cap_small_cut += part.skipped_mffc_cap_small_cut;
  total.skipped_mffc_cap += part.skipped_mffc_cap;
  total.skipped_no_subgraph += part.skipped_no_subgraph;
  total.subgraphs_tried += part.subgraphs_tried;
  total.discarded_root_hit += part.discarded_root_hit;
  total.rejected_gain += part.rejected_gain;
  total.pruned_not_better += part.pruned_not_better;
  total.rejected_depth += part.rejected_depth;
  total.hash_lookups += part.hash_lookups;
  total.reused_nodes += part.reused_nodes;
  total.candidates += part.candidates;
  total.total_gain += part.total_gain;
}

void evaluate_impl(const Aig& g, const Analysis& a, const CutSet& cuts,
                   std::uint32_t max_depth, std::vector<Candidate>& out,
                   EvalStats& st, CpuExecutor* cpu, bool zero_gain) {
  out.clear();
  st = {};
  const NodeId end = g.num_nodes();
  const std::uint32_t roots = g.num_ands();
  if (roots == 0 || end > kMaxNodeId - kMaxLocal - 1) return;  // virtual IDs must fit

  StructHash hash;
  hash.build(g);
  const auto team = cpu ? std::min(cpu->threads(), 1 + (roots - 1) / kRootsPerWorker) : 1u;
  if (team == 1) {
    st = Evaluator(g, a, cuts, max_depth, hash, zero_gain ? 0 : 1).run(g.first_and(), end, out);
    return;
  }

  struct Chunk {
    std::vector<Candidate> candidates;
    EvalStats stats;
    std::exception_ptr error;
  };
  std::vector<Chunk> chunks(team);
  cpu->for_each(0, team, 1, [&](std::uint32_t worker) {
    const std::uint32_t width = roots / team;
    const std::uint32_t extra = roots % team;
    const NodeId first = g.first_and() + worker * width + std::min(worker, extra);
    const NodeId last = first + width + (worker < extra);
    auto& chunk = chunks[worker];
    try {
      chunk.stats = Evaluator(g, a, cuts, max_depth, hash, zero_gain ? 0 : 1).run(first, last, chunk.candidates);
    } catch (...) {
      chunk.error = std::current_exception();
    }
  });
  for (const auto& chunk : chunks) {
    if (chunk.error) std::rethrow_exception(chunk.error);
    add_stats(st, chunk.stats);
  }
  out.reserve(static_cast<std::size_t>(st.candidates));
  for (auto& chunk : chunks) {
    out.insert(out.end(), std::make_move_iterator(chunk.candidates.begin()),
               std::make_move_iterator(chunk.candidates.end()));
  }
}

}  // namespace

void evaluate(const Aig& g, const Analysis& a, const CutSet& cuts,
              std::uint32_t max_depth, std::vector<Candidate>& out,
              EvalStats& st, bool zero_gain) {
  evaluate_impl(g, a, cuts, max_depth, out, st, nullptr, zero_gain);
}

void evaluate(const Aig& g, const Analysis& a, const CutSet& cuts,
              std::uint32_t max_depth, std::vector<Candidate>& out,
              EvalStats& st, CpuExecutor& cpu, bool zero_gain) {
  evaluate_impl(g, a, cuts, max_depth, out, st, &cpu, zero_gain);
}

}  // namespace aig
