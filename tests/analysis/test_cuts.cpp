#include <algorithm>
#include <cstdio>
#include <random>

#include "analysis/analysis.hpp"
#include "test_util.hpp"

using namespace aig;

namespace {

struct Exp {
  std::vector<NodeId> leaves;
  std::uint16_t truth;
  std::uint16_t value;
};

bool same(const Cut& c, const Exp& e) {
  if (c.size != e.leaves.size() || c.truth != e.truth || c.value != e.value) return false;
  for (std::size_t i = 0; i < e.leaves.size(); ++i)
    if (c.leaves[i] != e.leaves[i]) return false;
  for (std::size_t i = e.leaves.size(); i < 4; ++i)
    if (c.leaves[i] != 0) return false;
  return true;
}

void check_slots(const char* what, std::span<const Cut> got, const std::vector<Exp>& want) {
  // Golden slot lists were derived for 8 slots; other limits are covered by validate().
  if (kMaxCutsPerNode != 8) return;
  bool ok = got.size() == want.size();
  for (std::size_t i = 0; ok && i < want.size(); ++i) ok = same(got[i], want[i]);
  if (!ok) {
    std::println(stderr, "slot mismatch: {} (got {} cuts)", what, got.size());
    for (const Cut& c : got) {
      std::print(stderr, "  size={} truth={:04x} value={} leaves:", c.size, c.truth, c.value);
      for (int i = 0; i < c.size; ++i) std::print(stderr, " {}", c.leaves[i]);
      std::println(stderr, "");
    }
    ++aig::test::g_failures;
  }
}

// Balanced 8-input AND tree; POs: 15, 15, 13, 14.
Aig tree8() {
  Aig g = Aig::with_inputs(8);
  const Lit n9 = g.add_and(2, 4), n10 = g.add_and(6, 8), n11 = g.add_and(10, 12),
            n12 = g.add_and(14, 16);
  const Lit n13 = g.add_and(n9, n10), n14 = g.add_and(n11, n12);
  const Lit n15 = g.add_and(n13, n14);
  g.add_po(n15);
  g.add_po(n15);
  g.add_po(n13);
  g.add_po(n14);
  return g;
}

bool depends_on(std::uint16_t t, int var) {
  static constexpr std::uint16_t m0[4] = {0x5555, 0x3333, 0x0F0F, 0x00FF};
  static constexpr std::uint16_t m1[4] = {0xAAAA, 0xCCCC, 0xF0F0, 0xFF00};
  return (t & m0[var]) != ((t & m1[var]) >> (1 << var));
}

// Structural validation of a cut set against simulation.
void validate(const Aig& g, const Analysis& a, const CutSet& cs, const char* tag) {
  CHECK(cs.begin.size() == g.num_nodes() + 1);
  // sim[pi][node]: value of every node under PI assignment `pi`.
  std::vector<std::vector<std::uint8_t>> sim(std::size_t{1} << g.num_pis,
                                            std::vector<std::uint8_t>(g.num_nodes(), 0));
  for (std::size_t pi = 0; pi < sim.size(); ++pi) {
    auto& v = sim[pi];
    for (std::uint32_t i = 0; i < g.num_pis; ++i) v[i + 1] = (pi >> i) & 1;
    auto val = [&](Lit l) { return v[lit_id(l)] ^ static_cast<std::uint8_t>(lit_is_complement(l)); };
    for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) v[id] = val(g.fanin0[id]) & val(g.fanin1[id]);
  }
  for (NodeId n = 0; n < g.num_nodes(); ++n) {
    const auto cuts = cs.of(n);
    CHECK(!cuts.empty() && cuts.size() <= kMaxCutsPerNode);
    if (n != 0) CHECK(cuts[0].size == 1 && cuts[0].leaves[0] == n && cuts[0].truth == 0xAAAA);
    for (std::size_t s = 0; s < cuts.size(); ++s) {
      const Cut& c = cuts[s];
      if (c.size > kMaxCutLeaves) {
        std::println(stderr, "{}: node {} slot {} has invalid size {}", tag, n, s, c.size);
        ++aig::test::g_failures;
        continue;
      }
      for (int i = 1; i < c.size; ++i) CHECK(c.leaves[i - 1] < c.leaves[i]);
      for (int i = c.size; i < 4; ++i) CHECK(c.leaves[i] == 0);
      for (int i = 0; i < c.size; ++i) {
        CHECK(depends_on(c.truth, i));  // support minimal
        CHECK(c.leaves[i] != 0);        // constants never appear as leaves
      }
      for (int i = c.size; i < 4; ++i) CHECK(!depends_on(c.truth, i));
      for (std::uint64_t pi = 0; pi < (1ull << g.num_pis); ++pi) {
        const auto& val = sim[pi];
        unsigned asg = 0;
        for (int i = 0; i < c.size; ++i) asg |= static_cast<unsigned>(val[c.leaves[i]]) << i;
        if (val[n] != ((c.truth >> asg) & 1)) {
          std::println(stderr, "{}: truth mismatch node {} slot {}", tag, n, s);
          ++aig::test::g_failures;
          break;
        }
      }
      std::uint32_t sum = 0, ones = 0;
      for (int i = 0; i < c.size; ++i) {
        sum += a.fanout[c.leaves[i]];
        ones += a.fanout[c.leaves[i]] == 1;
      }
      const std::uint32_t want = c.size < 2 ? 1001u : ones > 3 ? 5 - ones : std::min(sum, 1000u);
      CHECK(c.value == want);
      // No duplicates, and no cut contains an earlier-or-smaller one.
      for (std::size_t t = 0; t < cuts.size(); ++t) {
        if (t == s || s == 0) continue;  // trivial cut is exempt
        const Cut& d = cuts[t];
        if (d.size > c.size) continue;
        bool subset = true;
        for (int i = 0; i < d.size && subset; ++i)
          subset = std::find(c.leaves.begin(), c.leaves.begin() + c.size, d.leaves[i]) !=
                   c.leaves.begin() + c.size;
        if ((d.size < c.size || t < s) && subset) { std::println(stderr, "{}: dominance node {} slots {} {} sizes {} {}", tag, n, t, s, d.size, c.size); ++aig::test::g_failures; }
      }
    }
  }
}

}  // namespace

int main() {
  {
    // Every slot of nodes 9, 13 and 15. The root gets 9 candidates for 8
    // slots, so the 4-leaf all-fanout-1 cut {9,10,11,12} (value 1) is evicted.
    Aig g = tree8();
    Analysis a;
    analyze(g, a);
    CutSet cs;
    enumerate_cuts(g, a, cs);
    check_slots("const", cs.of(0), {{{}, 0x0000, 1001}});
    check_slots("pi1", cs.of(1), {{{1}, 0xAAAA, 1001}});
    check_slots("n9", cs.of(9), {{{9}, 0xAAAA, 1001}, {{1, 2}, 0x8888, 2}});
    check_slots("n13", cs.of(13),
                {{{13}, 0xAAAA, 1001},
                 {{9, 10}, 0x8888, 2},
                 {{3, 4, 9}, 0x8080, 3},
                 {{1, 2, 10}, 0x8080, 3},
                 {{1, 2, 3, 4}, 0x8000, 1}});
    check_slots("n15", cs.of(15),
                {{{15}, 0xAAAA, 1001},
                 {{13, 14}, 0x8888, 4},
                 {{11, 12, 13}, 0x8080, 4},
                 {{7, 8, 11, 13}, 0x8000, 5},
                 {{5, 6, 12, 13}, 0x8000, 5},
                 {{9, 10, 14}, 0x8080, 4},
                 {{1, 2, 10, 14}, 0x8000, 5},
                 {{3, 4, 9, 14}, 0x8000, 5}});
    validate(g, a, cs, "tree8");
  }
  {
    // (a&b)|(a&!b) == a: the 2-leaf cut {n5,n6}... see expected slots below.
    Aig g = Aig::with_inputs(2);
    const Lit n3 = g.add_and(2, 4);
    const Lit n4 = g.add_and(2, lit_not(4));
    const Lit n5 = g.add_and(lit_not(n3), lit_not(n4));  // !a
    g.add_po(lit_not(n5));
    Analysis a;
    analyze(g, a);
    CutSet cs;
    enumerate_cuts(g, a, cs);
    // {1,2} (truth !a over a,b) dominates the stored {1,2,3} and {1,2,4},
    // takes a freed slot and then minimises to {1}; enumeration stops there.
    check_slots("n5", cs.of(5),
                {{{5}, 0xAAAA, 1001}, {{3, 4}, 0x1111, 2}, {{1}, 0x5555, 1001}});
    validate(g, a, cs, "minimise");
  }
  {
    // ((a&b)|(a&!b)) & ((c&d)|(c&!d)) minimises to {a,c} = a&c.
    Aig g = Aig::with_inputs(4);
    auto redundant = [&](Lit x, Lit y) {
      const Lit p = g.add_and(x, y), q = g.add_and(x, lit_not(y));
      return lit_not(g.add_and(lit_not(p), lit_not(q)));  // == x
    };
    const Lit l = redundant(2, 4), r = redundant(6, 8);
    g.add_po(g.add_and(l, r));
    Analysis a;
    analyze(g, a);
    CutSet cs;
    enumerate_cuts(g, a, cs);
    bool found = false;
    for (const Cut& c : cs.of(lit_id(g.pos[0])))
      if (c.size == 2 && c.leaves[0] == 1 && c.leaves[1] == 3 && c.truth == 0x8888) found = true;
    CHECK(found);
    validate(g, a, cs, "minimise2");
  }
  {
    // Constant fanins.
    Aig g = Aig::with_inputs(2);
    const Lit z = g.add_and(2, kLitFalse);   // 3 = 0
    const Lit o = g.add_and(4, kLitTrue);    // 4 = b
    const Lit c = g.add_and(2, lit_not(2));  // 5 = 0
    const Lit d = g.add_and(o, lit_not(z));  // 6 = b
    g.add_po(z);
    g.add_po(c);
    g.add_po(d);
    Analysis a;
    analyze(g, a);
    CutSet cs;
    enumerate_cuts(g, a, cs);
    check_slots("and0", cs.of(3), {{{3}, 0xAAAA, 1001}, {{}, 0x0000, 1001}});
    check_slots("and-true", cs.of(4), {{{4}, 0xAAAA, 1001}, {{2}, 0xAAAA, 1001}});
    validate(g, a, cs, "const");
  }
  {
    // Random DAGs: simulation of every cut plus structural invariants.
    for (unsigned seed = 1; seed <= 300; ++seed) {
      std::mt19937 rng(seed);
      const std::uint32_t pis = 2 + rng() % 7, ands = 1 + rng() % 60;
      Aig g = Aig::with_inputs(pis);
      for (std::uint32_t i = 0; i < ands; ++i) {
        const NodeId top = g.num_nodes();
        auto pick = [&] {  // biased to recent nodes so cones get deep
          const NodeId lo = (rng() % 3 == 0 || top < 8) ? 0 : top - 8;
          return make_lit(lo + rng() % (top - lo), rng() & 1);
        };
        const Lit x = pick(), y = pick();
        g.add_and(x, y);
      }
      for (int i = 0, k = 1 + rng() % 4; i < k; ++i)
        g.add_po(make_lit(rng() % g.num_nodes(), rng() & 1));
      Analysis a;
      analyze(g, a);
      CutSet cs;
      enumerate_cuts(g, a, cs);
      const int before = aig::test::g_failures;
      validate(g, a, cs, "random");
      if (aig::test::g_failures != before) {
        std::println(stderr, "failing seed {}", seed);
        break;
      }
    }
  }
  return aig::test::finish("test_cuts");
}
