// Candidate evaluation: hand-built fixtures, hash-hit rules, depth rejection,
// tie-breaks and randomized end-to-end checks (replacement truth table on the
// cut leaves, application through the canonicalizer, allocation behaviour).
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#include <atomic>
#include <cstdlib>
#include <map>
#include <new>
#include <random>
#include <vector>

#include "aig/canon.hpp"
#include "analysis/cpu_executor.hpp"
#include "eval/candidate.hpp"
#include "test_util.hpp"

using namespace aig;
using aig::test::finish;

// ---- allocation counting (global replacement, test binary only) ----------
static std::atomic<std::uint64_t> g_allocs{0};
void* operator new(std::size_t n) {
  g_allocs.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

// ---- test-local analysis and cut enumeration (D1 replaces these later) ----
Analysis make_analysis(const Aig& g) {
  Analysis a;
  const std::uint32_t n = g.num_nodes();
  a.fanout.assign(n, 0);
  for (NodeId id = g.first_and(); id < n; ++id) {
    ++a.fanout[lit_id(g.fanin0[id])];
    ++a.fanout[lit_id(g.fanin1[id])];
  }
  for (Lit po : g.pos) ++a.fanout[lit_id(po)];
  a.level = compute_levels(g);
  a.rev_level.assign(n, 0);
  for (Lit po : g.pos) a.rev_level[lit_id(po)] = 1;  // PO object is level 0
  for (NodeId id = n; id-- > g.first_and();) {
    for (Lit f : {g.fanin0[id], g.fanin1[id]}) {
      auto& r = a.rev_level[lit_id(f)];
      r = std::max(r, a.rev_level[id] + 1);
    }
  }
  a.depth = depth(g);
  return a;
}

constexpr std::array<std::uint16_t, 4> kVar{0xAAAA, 0xCCCC, 0xF0F0, 0xFF00};

// Truth of `node` over `leaves` (leaf i -> kVar[i]); stops at the leaves.
std::uint16_t node_truth(const Aig& g, NodeId node, const std::vector<NodeId>& leaves,
                         std::map<NodeId, std::uint16_t>& memo) {
  for (std::size_t i = 0; i < leaves.size(); ++i)
    if (leaves[i] == node) return kVar[i];
  if (node == 0) return 0;
  auto it = memo.find(node);
  if (it != memo.end()) return it->second;
  CHECK(g.is_and(node));
  if (!g.is_and(node)) return 0;
  auto lit = [&](Lit l) {
    const std::uint16_t v = node_truth(g, lit_id(l), leaves, memo);
    return static_cast<std::uint16_t>(lit_is_complement(l) ? ~v : v);
  };
  const auto v = static_cast<std::uint16_t>(lit(g.fanin0[node]) & lit(g.fanin1[node]));
  memo[node] = v;
  return v;
}

CutSet naive_cuts(const Aig& g) {
  struct SCut {
    std::vector<NodeId> leaves;
    std::uint16_t truth;
  };
  const std::uint32_t n = g.num_nodes();
  std::vector<std::vector<SCut>> all(n);
  CutSet cs;
  cs.begin.push_back(0);
  for (NodeId id = 0; id < n; ++id) {
    std::vector<Cut> out;
    if (id == 0) {
      all[0].push_back({{}, 0});
    } else if (g.is_pi(id)) {
      all[id].push_back({{id}, kVar[0]});
    } else {
      std::vector<SCut> mine;
      for (const SCut& ca : all[lit_id(g.fanin0[id])])
        for (const SCut& cb : all[lit_id(g.fanin1[id])]) {
          std::vector<NodeId> u = ca.leaves;
          u.insert(u.end(), cb.leaves.begin(), cb.leaves.end());
          std::sort(u.begin(), u.end());
          u.erase(std::unique(u.begin(), u.end()), u.end());
          if (u.size() > 4 || mine.size() >= 7) continue;
          bool dup = false;
          for (const SCut& m : mine) dup |= m.leaves == u;
          if (dup) continue;
          std::map<NodeId, std::uint16_t> memo;
          mine.push_back({u, node_truth(g, id, u, memo)});
        }
      for (const SCut& m : mine) {
        // support minimization
        std::vector<NodeId> leaves;
        std::uint16_t t = m.truth;
        std::vector<std::size_t> keep;
        for (std::size_t i = 0; i < m.leaves.size(); ++i) {
          const std::uint16_t v = kVar[i];
          if (static_cast<std::uint16_t>((t & ~v) << (1u << i)) != (t & v)) keep.push_back(i);
        }
        std::map<NodeId, std::uint16_t> memo;
        for (std::size_t i : keep) leaves.push_back(m.leaves[i]);
        Cut c{};
        c.size = static_cast<std::uint8_t>(leaves.size());
        for (std::size_t i = 0; i < leaves.size(); ++i) c.leaves[i] = leaves[i];
        // re-express truth over the kept leaves by evaluating the cone
        std::uint16_t nt = 0;
        for (std::uint32_t row = 0; row < 16; ++row) {
          std::uint32_t old_row = 0;
          for (std::size_t j = 0; j < keep.size(); ++j)
            if ((row >> j) & 1u) old_row |= 1u << keep[j];
          if ((t >> old_row) & 1u) nt |= static_cast<std::uint16_t>(1u << row);
        }
        c.truth = nt;
        bool dup = false;
        for (const Cut& o : out) dup |= o.size == c.size && o.leaves == c.leaves;
        if (!dup) out.push_back(c);
        all[id].push_back(m);
      }
      all[id].push_back({{id}, kVar[0]});
      Cut triv{};
      triv.size = 1;
      triv.leaves[0] = id;
      triv.truth = kVar[0];
      out.push_back(triv);
    }
    if (id == 0 || g.is_pi(id)) {
      Cut c{};
      c.size = static_cast<std::uint8_t>(id == 0 ? 0 : 1);
      c.leaves[0] = id == 0 ? 0 : id;
      c.truth = id == 0 ? 0 : kVar[0];
      out.push_back(c);
    }
    for (const Cut& c : out) cs.cuts.push_back(c);
    cs.begin.push_back(static_cast<std::uint32_t>(cs.cuts.size()));
  }
  return cs;
}

// Hand-built CutSet: cuts[node] for the given nodes, none elsewhere.
CutSet hand_cuts(const Aig& g, const std::map<NodeId, std::vector<Cut>>& m) {
  CutSet cs;
  cs.begin.push_back(0);
  for (NodeId id = 0; id < g.num_nodes(); ++id) {
    auto it = m.find(id);
    if (it != m.end())
      for (const Cut& c : it->second) cs.cuts.push_back(c);
    cs.begin.push_back(static_cast<std::uint32_t>(cs.cuts.size()));
  }
  return cs;
}

Cut make_cut(std::vector<NodeId> leaves, std::uint16_t truth) {
  Cut c{};
  c.size = static_cast<std::uint8_t>(leaves.size());
  for (std::size_t i = 0; i < leaves.size(); ++i) c.leaves[i] = leaves[i];
  c.truth = truth;
  return c;
}
Cut trivial_cut(NodeId id) { return make_cut({id}, 0xAAAA); }

std::uint16_t rep_truth(const Aig& g, const Candidate& c, const Cut& cut) {
  const std::vector<NodeId> leaves(cut.leaves.begin(), cut.leaves.begin() + cut.size);
  std::vector<std::uint16_t> local;
  std::map<NodeId, std::uint16_t> memo;
  auto ref = [&](RepRef r) -> std::uint16_t {
    std::uint16_t v;
    if (r.is_local()) {
      CHECK(r.index() < local.size());
      v = r.index() < local.size() ? local[r.index()] : 0;
    } else {
      v = node_truth(g, r.index(), leaves, memo);
    }
    return static_cast<std::uint16_t>(r.is_complement() ? ~v : v);
  };
  for (const auto& a : c.rep.ands) local.push_back(ref(a[0]) & ref(a[1]));
  return ref(c.rep.outputs[0]);
}

// Evaluates with D = current depth unless `d` is given.
struct Run {
  Analysis a;
  std::vector<Candidate> out;
  EvalStats st;
};
Run run_eval(const Aig& g, const CutSet& cs, std::int64_t d = -1) {
  Run r;
  r.a = make_analysis(g);
  evaluate(g, r.a, cs, d < 0 ? r.a.depth : static_cast<std::uint32_t>(d), r.out, r.st);
  return r;
}

// ---- fixtures --------------------------------------------------------------
// PIs 1..4 = a,b,c,d.
void small_cut_padding() {
  Aig g = Aig::with_inputs(4);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2), d = g.pi_lit(3);
  auto or2 = [&](Lit x, Lit y) { return lit_not(g.add_and(lit_not(x), lit_not(y))); };
  const Lit o1 = or2(g.add_and(a, b), g.add_and(a, lit_not(b)));  // == a
  const Lit o2 = or2(g.add_and(c, d), g.add_and(c, lit_not(d)));  // == c
  const Lit r = g.add_and(o1, o2);
  g.add_po(r);
  const CutSet cs = hand_cuts(g, {{lit_id(r), {make_cut({1, 3}, 0x8888), trivial_cut(lit_id(r))}}});
  const Run run = run_eval(g, cs);
  CHECK(run.out.size() == 1);
  if (run.out.size() != 1) return;
  const Candidate& c0 = run.out[0];
  CHECK(c0.root == lit_id(r) && c0.gain == 6 && c0.rep.ands.size() == 1);
  CHECK(c0.own.size() == 7 && c0.own.back() == c0.root);
  CHECK((c0.prot == std::vector<NodeId>{1, 3}));
  CHECK(c0.new_level == 1 && c0.cut_slot == 0);
  CHECK(rep_truth(g, c0, cs.of(c0.root)[0]) == 0x8888);
}

void const_and_literal_cuts() {
  Aig g = Aig::with_inputs(2);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1);
  const Lit r1 = g.add_and(a, a);               // == a
  const Lit r2 = g.add_and(lit_not(b), lit_not(b));  // == !b
  const Lit r3 = g.add_and(a, lit_not(a));      // == 0
  g.add_po(r1);
  g.add_po(r2);
  g.add_po(r3);
  const CutSet cs = hand_cuts(
      g, {{lit_id(r1), {make_cut({1}, 0xAAAA)}},
          {lit_id(r2), {make_cut({2}, 0x5555)}},
          {lit_id(r3), {make_cut({}, 0x0000)}}});
  const Run run = run_eval(g, cs);
  CHECK(run.out.size() == 3);
  if (run.out.size() != 3) return;
  CHECK(run.out[0].gain == 1 && run.out[0].rep.ands.empty());
  CHECK(run.out[0].rep.outputs[0] == RepRef::old_lit(a) && run.out[0].new_level == 0);
  CHECK((run.out[0].prot == std::vector<NodeId>{1}));
  CHECK(run.out[1].rep.outputs[0] == RepRef::old_lit(lit_not(b)));  // node == !b
  CHECK(run.out[2].rep.outputs[0] == RepRef::old_lit(kLitFalse));
  CHECK(run.out[2].prot.empty());
  for (const Candidate& c : run.out) CHECK(c.root == c.own.back() && c.own.size() == 1);
}

// r = s1 & s2 with s1 = a&b, s2 = a&!b: constant 0 on the empty cut.
void mffc_shared_node() {
  Aig g = Aig::with_inputs(2);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1);
  const Lit s1 = g.add_and(a, b), s2 = g.add_and(a, lit_not(b));
  const Lit r = g.add_and(s1, s2);
  g.add_po(r);
  CutSet cs = hand_cuts(g, {{lit_id(r), {make_cut({}, 0)}}});
  Run run = run_eval(g, cs);
  CHECK(run.out.size() == 1 && run.out[0].gain == 3);
  CHECK((run.out[0].own == std::vector<NodeId>{lit_id(s1), lit_id(s2), lit_id(r)}));
  g.add_po(s1);  // s1 now shared with a PO: stays alive
  run = run_eval(g, cs);
  CHECK(run.out.size() == 1 && run.out[0].gain == 2);
  CHECK((run.out[0].own == std::vector<NodeId>{lit_id(s2), lit_id(r)}));
}

void mffc_cap() {
  Aig g = Aig::with_inputs(2);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1);
  Lit z = g.add_and(a, b);
  for (int i = 0; i < 49; ++i) z = g.add_and(z, i % 2 ? a : b);
  const Lit r = g.add_and(z, lit_not(z));  // unsimplified x & !x
  g.add_po(r);
  const CutSet cs = hand_cuts(g, {{lit_id(r), {make_cut({}, 0)}}});
  const Run run = run_eval(g, cs);
  CHECK(run.out.empty() && run.st.skipped_mffc_cap_small_cut == 1 && run.st.skipped_mffc_cap == 0);
}

// AND3 fixtures. Returns root literal; PIs a,b,c = 1,2,3.
void hash_reuse_and_duplicate_root() {
  // r duplicates u = a&b (lower ID, outside the MFFC): free reuse.
  Aig g = Aig::with_inputs(2);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1);
  const Lit u = g.add_and(a, b);
  const Lit r = g.add_and(b, a);
  g.add_po(u);
  g.add_po(r);
  const CutSet cs = hand_cuts(g, {{lit_id(r), {make_cut({1, 2}, 0x8888)}}});
  const Run run = run_eval(g, cs);
  CHECK(run.out.size() == 1);
  if (run.out.size() != 1) return;
  CHECK(run.out[0].gain == 1 && run.out[0].rep.ands.empty());
  CHECK(run.out[0].rep.outputs[0] == RepRef::old_lit(u));
  CHECK((run.out[0].prot == std::vector<NodeId>{1, 2, lit_id(u)}));
  // The lower-ID duplicate itself hits only itself: discarded, no candidate.
  const CutSet cs2 = hand_cuts(g, {{lit_id(u), {make_cut({1, 2}, 0x8888)}}});
  const Run run2 = run_eval(g, cs2);
  CHECK(run2.out.empty() && run2.st.discarded_root_hit >= 1);
}

// r = (a&b)&(a&c) over cut {a,b,c}; w = b&c placed before or after r.
Aig and3_graph(bool w_before, NodeId& root, NodeId& w_id) {
  Aig g = Aig::with_inputs(3);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
  Lit w = kLitInvalid;
  if (w_before) w = g.add_and(b, c);
  const Lit n1 = g.add_and(a, b), n2 = g.add_and(a, c);
  const Lit r = g.add_and(n1, n2);
  if (!w_before) w = g.add_and(b, c);
  g.add_po(r);
  g.add_po(w);
  root = lit_id(r);
  w_id = lit_id(w);
  return g;
}

void hash_id_rule() {
  NodeId root = 0, w = 0;
  for (bool before : {true, false}) {
    const Aig g = and3_graph(before, root, w);
    const CutSet cs = hand_cuts(g, {{root, {make_cut({1, 2, 3}, 0x8080)}}});
    const Run run = run_eval(g, cs);
    CHECK(run.out.size() == 1);
    if (run.out.size() != 1) continue;
    const Candidate& c = run.out[0];
    CHECK(rep_truth(g, c, cs.of(root)[0]) == 0x8080);
    // reuse w = b&c whatever its ID: a & w costs 1 new node, MFFC is 3
    CHECK(c.gain == 2);
    CHECK(std::binary_search(c.prot.begin(), c.prot.end(), w));
  }
}

// r = (a&b) & c: the subgraph (a&b)&c hits n1 inside the MFFC and then the
// root itself and is discarded; the others cost as much as the MFFC.
void root_hit_discard() {
  Aig g = Aig::with_inputs(3);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
  const Lit n1 = g.add_and(a, b);
  const Lit r = g.add_and(n1, c);
  g.add_po(r);
  g.add_po(a);  // two single-fanout leaves at most, else the ABC heuristic skips the cut
  const CutSet cs = hand_cuts(g, {{lit_id(r), {make_cut({1, 2, 3}, 0x8080)}}});
  const Run run = run_eval(g, cs);
  CHECK(run.out.empty() && run.st.discarded_root_hit >= 1);
}

// r = (a&b)&c with c deep and w = b&c outside: a&w would save a node but add
// a level, so it is rejected at D = depth and accepted at D + 1.
void depth_rejection() {
  Aig g = Aig::with_inputs(6);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1);
  Lit c = g.add_and(g.pi_lit(2), g.pi_lit(3));
  c = g.add_and(c, g.pi_lit(4));
  c = g.add_and(c, g.pi_lit(5));  // level 3
  const Lit w = g.add_and(b, c);
  const Lit n1 = g.add_and(a, b);
  const Lit r = g.add_and(n1, c);
  g.add_po(r);
  g.add_po(w);
  const CutSet cs = hand_cuts(
      g, {{lit_id(r), {make_cut({1, 2, lit_id(c)}, 0x8080)}}});
  Run run = run_eval(g, cs);
  CHECK(run.a.depth == 4);
  CHECK(run.out.empty() && run.st.rejected_depth >= 1);
  run = run_eval(g, cs, run.a.depth + 1);
  CHECK(run.out.size() == 1);
  if (run.out.size() == 1) {
    CHECK(run.out[0].gain == 1 && run.out[0].new_level == 5);
    CHECK(rep_truth(g, run.out[0], cs.of(lit_id(r))[0]) == 0x8080);
  }
}

// Tie-breaks: identical cuts keep the first slot; a larger gain in a later
// slot wins; among equal gains the lower new level wins.
void tie_breaks() {
  NodeId root = 0, w = 0;
  const Aig g = and3_graph(true, root, w);
  const Cut c3 = make_cut({1, 2, 3}, 0x8080);
  {
    const CutSet cs = hand_cuts(g, {{root, {c3, c3}}});
    const Run run = run_eval(g, cs);
    CHECK(run.out.size() == 1 && run.out[0].cut_slot == 0);
  }
  {
    // slot 0: cut {n1, n2} (MFFC {root}, AND hits root: no candidate);
    // slot 1: the 3-leaf cut with gain 2.
    const CutSet cs = hand_cuts(g, {{root, {make_cut({5, 6}, 0x8888), c3}}});
    const Run run = run_eval(g, cs);
    CHECK(run.out.size() == 1 && run.out[0].cut_slot == 1 && run.out[0].gain == 2);
  }
  {
    // Two reusable decompositions of the same root with equal gain but
    // different levels: wab = a&b and wbc = b&c both exist before the root;
    // c is deep so (wab & c) is one level lower than a & wbc.
    Aig h = Aig::with_inputs(5);
    const Lit a = h.pi_lit(0), b = h.pi_lit(1);
    Lit c = h.add_and(h.pi_lit(2), h.pi_lit(3));
    c = h.add_and(c, h.pi_lit(4));  // level 2
    const Lit wab = h.add_and(a, b), wbc = h.add_and(b, c);
    const Lit n1 = h.add_and(a, b), n2 = h.add_and(a, c);
    const Lit r = h.add_and(n1, n2);
    h.add_po(r);
    h.add_po(wab);
    h.add_po(wbc);
    const CutSet cs = hand_cuts(h, {{lit_id(r), {make_cut({1, 2, lit_id(c)}, 0x8080)}}});
    const Run run = run_eval(h, cs, 100);
    CHECK(run.out.size() == 1);
    if (run.out.size() == 1) {
      CHECK(run.out[0].gain == 2);
      CHECK(run.out[0].new_level == 3);  // (wab & c)
      CHECK(rep_truth(h, run.out[0], cs.of(lit_id(r))[0]) == 0x8080);
    }
  }
}

// ---- randomized end-to-end ---------------------------------------------------
void check_candidates(const Aig& g, const CutSet& cs, const Run& run, std::uint32_t d) {
  const auto tt = aig::test::truth_tables(g);
  NodeId prev = 0;
  for (const Candidate& c : run.out) {
    CHECK(c.root > prev);
    prev = c.root;
    CHECK(c.gain > 0);
    CHECK(c.rep.roots == std::vector<NodeId>{c.root} && c.rep.outputs.size() == 1);
    CHECK(std::is_sorted(c.own.begin(), c.own.end()) && c.own.back() == c.root);
    CHECK(std::is_sorted(c.prot.begin(), c.prot.end()));
    for (NodeId p : c.prot) {
      CHECK(p != c.root);
      CHECK(!std::binary_search(c.own.begin(), c.own.end(), p));
    }
    CHECK(static_cast<std::int64_t>(c.new_level) <=
          static_cast<std::int64_t>(d) + 1 - run.a.rev_level[c.root]);
    CHECK(c.cut_slot < cs.of(c.root).size());
    if (c.cut_slot >= cs.of(c.root).size()) continue;
    const Cut& cut = cs.of(c.root)[c.cut_slot];
    CHECK(rep_truth(g, c, cut) == cut.truth);
    // Apply this single replacement; function is preserved, area drops by >= gain.
    auto res = canonicalize(g, std::span<const Replacement>(&c.rep, 1));
    CHECK_OK(res);
    if (!res) continue;
    CHECK(aig::test::truth_tables(*res) == tt);
    auto base = canonicalize(g);
    CHECK_OK(base);
    if (base)
      CHECK(static_cast<std::int64_t>(base->num_ands()) - res->num_ands() >= c.gain);
  }
}

void random_graphs() {
  std::mt19937_64 rng(20261203);
  std::uint64_t total = 0;
  for (int iter = 0; iter < 250; ++iter) {
    const auto pis = static_cast<std::uint32_t>(3 + rng() % 7);
    const auto ands = static_cast<std::uint32_t>(10 + rng() % 140);
    const auto pos = static_cast<std::uint32_t>(1 + rng() % 6);
    auto cg = canonicalize(aig::test::random_aig(rng, pis, ands, pos));
    CHECK_OK(cg);
    if (!cg) continue;
    const Aig& g = *cg;
    const CutSet cs = naive_cuts(g);
    const Analysis a = make_analysis(g);
    for (std::uint32_t d : {a.depth, a.depth + 3}) {
      Run run;
      run.a = a;
      evaluate(g, a, cs, d, run.out, run.st);
      check_candidates(g, cs, run, d);
      total += run.out.size();
      // deterministic
      std::vector<Candidate> again;
      EvalStats st2;
      evaluate(g, a, cs, d, again, st2);
      CHECK(again.size() == run.out.size());
      for (std::size_t i = 0; i < again.size() && i < run.out.size(); ++i) {
        CHECK(again[i].root == run.out[i].root && again[i].gain == run.out[i].gain &&
              again[i].subgraph == run.out[i].subgraph &&
              again[i].rep.ands == run.out[i].rep.ands);
      }
    }
  }
  CHECK(total > 0);
  std::println("random graphs: {} candidates checked", total);
}

// End-to-end with the real analyzer and cut enumerator.
void random_graphs_real_cuts() {
  std::mt19937_64 rng(424242);
  std::uint64_t total = 0;
  for (int iter = 0; iter < 150; ++iter) {
    const auto pis = static_cast<std::uint32_t>(3 + rng() % 7);
    const auto ands = static_cast<std::uint32_t>(10 + rng() % 200);
    auto cg = canonicalize(aig::test::random_aig(rng, pis, ands, 1 + rng() % 6));
    CHECK_OK(cg);
    if (!cg) continue;
    Run run;
    analyze(*cg, run.a);
    CutSet cs;
    enumerate_cuts(*cg, run.a, cs);
    const Analysis mine = make_analysis(*cg);
    CHECK(mine.level == run.a.level && mine.fanout == run.a.fanout);
    for (std::uint32_t d : {run.a.depth, run.a.depth + 2}) {
      evaluate(*cg, run.a, cs, d, run.out, run.st);
      check_candidates(*cg, cs, run, d);
      total += run.out.size();
    }
  }
  CHECK(total > 0);
  std::println("real cuts: {} candidates checked", total);
}

void no_hot_loop_allocations() {
  std::mt19937_64 rng(7);
  auto cg = canonicalize(aig::test::random_aig(rng, 8, 3000, 6));
  CHECK_OK(cg);
  if (!cg) return;
  const CutSet cs = naive_cuts(*cg);
  const Analysis a = make_analysis(*cg);
  std::vector<Candidate> out;
  EvalStats st;
  evaluate(*cg, a, cs, a.depth + 2, out, st);  // warm output capacity
  const std::uint64_t before = g_allocs.load();
  evaluate(*cg, a, cs, a.depth + 2, out, st);
  const std::uint64_t used = g_allocs.load() - before;
  std::println("allocations: {} for {} candidates, {} subgraphs tried", used,
               out.size(), st.subgraphs_tried);
  CHECK(st.subgraphs_tried > 100);
  CHECK(used <= 16 + 8 * out.size());  // fixed workspace + candidate vectors only
}

void parallel_root_chunks() {
  constexpr std::uint32_t copies = 1025;
  Aig g = Aig::with_inputs(2 * copies);
  for (std::uint32_t i = 0; i < copies; ++i) {
    const Lit a = g.pi_lit(2 * i);
    const Lit b = g.pi_lit(2 * i + 1);
    const Lit ab = g.add_and(a, b);
    const Lit anb = g.add_and(a, lit_not(b));
    g.add_po(lit_not(g.add_and(lit_not(ab), lit_not(anb))));
  }
  Analysis a;
  CutSet cs;
  analyze(g, a);
  enumerate_cuts(g, a, cs);
  CpuExecutor cpu(4);
  std::vector<Candidate> out;
  EvalStats st;
  for (int repeat = 0; repeat < 2; ++repeat) {
    evaluate(g, a, cs, a.depth, out, st, cpu);
    CHECK(st.roots == g.num_ands());
    CHECK(st.cuts_seen > st.roots && st.skipped_trivial_cut == st.roots);
    CHECK(st.candidates == out.size() && out.size() == copies);
    CHECK(st.total_gain == 3 * copies);
    for (std::size_t i = 0; i < out.size() && i < g.pos.size(); ++i) {
      const Candidate& c = out[i];
      CHECK(c.root == lit_id(g.pos[i]));
      CHECK(c.gain == 3 && c.new_level == 0);
      const Cut& cut = cs.of(c.root)[c.cut_slot];
      CHECK(rep_truth(g, c, cut) == cut.truth);
    }
  }
}

}  // namespace

int main() {
  small_cut_padding();
  const_and_literal_cuts();
  mffc_shared_node();
  mffc_cap();
  hash_reuse_and_duplicate_root();
  hash_id_rule();
  root_hit_discard();
  depth_rejection();
  tie_breaks();
  random_graphs();
  random_graphs_real_cuts();
  no_hot_loop_allocations();
  parallel_root_chunks();
  return finish("eval_test");
}
