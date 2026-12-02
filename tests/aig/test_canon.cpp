// Canonical order: full rehash with and without replacement descriptions.
#include <random>
#include <vector>

#include "aig/aiger.hpp"
#include "aig/canon.hpp"
#include "test_util.hpp"

using namespace aig;
using aig::test::finish;
using aig::test::random_aig;
using aig::test::truth_tables;

namespace {

Aig must(Result<Aig> r) {
  if (!r) {
    std::println(stderr, "unexpected error: {}", r.error().message);
    ++aig::test::g_failures;
    return Aig{};
  }
  return std::move(*r);
}

RepRef old(Lit lit) { return RepRef::old_lit(lit); }
RepRef loc(std::uint32_t k, bool c = false) { return RepRef::local(k, c); }

void hash_tag_collision() {
  // These distinct fanin pairs share a tag and initial slot at capacity 16.
  Aig g = Aig::with_inputs(lit_id(62491));
  g.add_po(g.add_and(31666, 36708));
  g.add_po(g.add_and(54983, 62491));
  g.add_po(g.add_and(62491, 54983));
  const Aig c = must(canonicalize(g));
  CHECK_OK(check_canonical(c));
  CHECK(c.num_ands() == 2 && c.num_pos() == 3);
  if (c.num_pos() != 3) return;
  CHECK(c.pos[0] != c.pos[1]);
  CHECK(c.pos[1] == c.pos[2]);
}

void random_dags() {
  std::mt19937_64 rng(20261202);
  Canonicalizer reused;
  for (int iter = 0; iter < 400; ++iter) {
    const auto pis = static_cast<std::uint32_t>(rng() % 11);
    const auto ands = static_cast<std::uint32_t>(rng() % 120);
    const auto pos = static_cast<std::uint32_t>(1 + rng() % 8);
    const Aig g = random_aig(rng, pis, ands, pos);
    const Aig c = must(canonicalize(g));
    CHECK_OK(check_canonical(c));
    CHECK(c.num_pis == g.num_pis && c.num_pos() == g.num_pos());
    CHECK(c.num_ands() <= g.num_ands());
    CHECK(truth_tables(c) == truth_tables(g));
    CHECK(must(canonicalize(c)) == c);              // idempotent
    CHECK(must(reused.run(g)) == c);                // buffers reusable
    // old_to_new: every surviving old node keeps its function.
    for (NodeId id = 0; id < g.num_nodes(); ++id) {
      const Lit l = reused.old_to_new()[id];
      if (id <= g.num_pis) CHECK(l == make_lit(id));
      if (l != kLitInvalid) CHECK(lit_id(l) < c.num_nodes());
    }
    // Export and import are byte stable.
    auto bytes = write_aiger(c);
    CHECK_OK(bytes);
    if (!bytes) return;
    const Aig back = must(read_aiger(*bytes));
    CHECK(back == c);
    auto rewritten = write_aiger(back);
    CHECK(rewritten && *rewritten == *bytes);
  }
}

void hand_cases() {
  // Empty AND graph with outputs on constants and inputs.
  {
    Aig g = Aig::with_inputs(2);
    g.add_po(kLitTrue);
    g.add_po(make_lit(2, true));
    g.add_po(make_lit(2, true));
    const Aig c = must(canonicalize(g));
    CHECK(c == g);
  }
  // The four simplifications and structural hashing (earlier key wins).
  {
    Aig g = Aig::with_inputs(2);
    const Lit a = g.pi_lit(0), b = g.pi_lit(1);
    const Lit n3 = g.add_and(b, a);            // a & b (unordered fanins)
    const Lit n4 = g.add_and(a, b);            // duplicate of n3
    const Lit n5 = g.add_and(a, kLitFalse);    // 0
    const Lit n6 = g.add_and(kLitTrue, n4);    // n4
    const Lit n7 = g.add_and(n6, n6);          // n4
    const Lit n8 = g.add_and(a, lit_not(a));   // 0
    const Lit n9 = g.add_and(n7, lit_not(b));  // (a&b)&!b, kept structurally
    for (Lit l : {n3, n4, n5, n6, n7, n8, lit_not(n9)}) g.add_po(l);
    Canonicalizer canon;
    const Aig c = must(canon.run(g));
    CHECK(c.num_ands() == 2);
    CHECK(c.fanin0[3] == 2 && c.fanin1[3] == 4);
    CHECK(c.fanin0[4] == 5 && c.fanin1[4] == 6);
    CHECK((c.pos == std::vector<Lit>{6, 6, 0, 6, 6, 0, 9}));
    CHECK(canon.old_to_new()[lit_id(n4)] == 6 && canon.old_to_new()[lit_id(n5)] == 0);
  }
  // Relative order kept, dangling nodes removed, shared node and duplicate
  // POs preserved.
  {
    Aig g = Aig::with_inputs(4);
    const Lit x = g.add_and(g.pi_lit(0), g.pi_lit(1));  // 5
    g.add_and(g.pi_lit(2), g.pi_lit(0));                // 6, dangling
    const Lit y = g.add_and(g.pi_lit(3), g.pi_lit(2));  // 7
    const Lit z = g.add_and(y, x);                      // 8 shares x
    const Lit w = g.add_and(lit_not(x), g.pi_lit(3));   // 9 shares x
    g.add_po(z);
    g.add_po(w);
    g.add_po(z);
    Canonicalizer canon;
    const Aig c = must(canon.run(g));
    CHECK(c.num_ands() == 4);
    CHECK(c.fanin0[5] == 2 && c.fanin1[5] == 4);
    CHECK(c.fanin0[6] == 6 && c.fanin1[6] == 8);
    CHECK(c.fanin0[7] == 10 && c.fanin1[7] == 12);
    CHECK(c.fanin0[8] == 8 && c.fanin1[8] == 11);
    CHECK((c.pos == std::vector<Lit>{14, 16, 14}));
    CHECK(canon.old_to_new()[6] == kLitInvalid);
  }
  // Non-topological input is rejected.
  {
    Aig g = Aig::with_inputs(1);
    g.add_and(make_lit(2), make_lit(1));
    CHECK_ERR(canonicalize(g), ErrorCode::kInvalidGraph);
  }
}

void replacements() {
  // Root re-expressed through a local AND that hashes onto an old node.
  {
    Aig g = Aig::with_inputs(3);
    const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
    const Lit n4 = g.add_and(a, b);
    const Lit n5 = g.add_and(n4, c);
    const Lit n6 = g.add_and(n5, a);  // = a & b & c
    g.add_po(n6);
    Replacement rep{{lit_id(n6)}, {{old(n4), old(c)}}, {loc(0)}};
    const Aig out = must(canonicalize(g, std::span(&rep, 1)));
    CHECK(out.num_ands() == 2);
    CHECK((out.pos == std::vector<Lit>{make_lit(5)}));
    CHECK(truth_tables(out) == truth_tables(g));
  }
  // Spec example: A is replaced by existing U, B reuses A to build A & d;
  // the result is U & d without rebuilding A's old structure.
  {
    Aig g = Aig::with_inputs(4);
    const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2), d = g.pi_lit(3);
    const Lit u = g.add_and(a, b);                    // 5
    const Lit x = g.add_and(a, c);                    // 6
    const Lit na = g.add_and(x, b);                   // 7 = A
    const Lit nb = g.add_and(na, c);                  // 8 = B
    g.add_po(nb);
    g.add_po(na);
    const Replacement reps[] = {
        {{lit_id(na)}, {}, {old(u)}},
        {{lit_id(nb)}, {{old(na), old(d)}}, {loc(0)}},
    };
    Canonicalizer canon;
    const Aig out = must(canon.run(g, reps));
    CHECK(out.num_ands() == 2);
    CHECK(out.fanin0[5] == 2 && out.fanin1[5] == 4);   // U
    CHECK(out.fanin0[6] == 8 && out.fanin1[6] == 10);  // U & d
    CHECK((out.pos == std::vector<Lit>{12, 10}));
    CHECK(canon.old_to_new()[lit_id(na)] == canon.old_to_new()[lit_id(u)]);
    CHECK(canon.old_to_new()[lit_id(x)] == kLitInvalid);
  }
  // Two roots sharing a local AND: new nodes go right before the earliest
  // root that uses them.
  {
    Aig g = Aig::with_inputs(4);
    const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2), d = g.pi_lit(3);
    const Lit n5 = g.add_and(a, b);
    const Lit n6 = g.add_and(c, d);
    const Lit r1 = g.add_and(n5, c);  // 7
    const Lit r2 = g.add_and(n6, a);  // 8
    const Lit n9 = g.add_and(r1, r2);
    g.add_po(n9);
    g.add_po(r2);
    Replacement rep{{lit_id(r1), lit_id(r2)},
                    {{old(a), old(c)}, {loc(0), old(b)}, {loc(0), old(d)}},
                    {loc(1), loc(2)}};
    const Aig out = must(canonicalize(g, std::span(&rep, 1)));
    CHECK(out.num_ands() == 4);
    CHECK(out.fanin0[5] == 2 && out.fanin1[5] == 6);    // a & c
    CHECK(out.fanin0[6] == 4 && out.fanin1[6] == 10);   // b & L0
    CHECK(out.fanin0[7] == 8 && out.fanin1[7] == 10);   // d & L0
    CHECK(out.fanin0[8] == 12 && out.fanin1[8] == 14);
    CHECK((out.pos == std::vector<Lit>{16, 14}));
    CHECK(truth_tables(out) == truth_tables(g));
  }
  // Outputs that are constants, inputs or complemented; locals that simplify
  // or are unused are not materialized.
  {
    Aig g = Aig::with_inputs(2);
    const Lit a = g.pi_lit(0), b = g.pi_lit(1);
    const Lit n3 = g.add_and(a, b);
    const Lit n4 = g.add_and(a, lit_not(b));
    const Lit n5 = g.add_and(n3, n4);
    g.add_po(n3);
    g.add_po(n4);
    g.add_po(n5);
    Replacement rep{{lit_id(n3), lit_id(n4), lit_id(n5)},
                    {{old(a), !old(a)}, {old(a), old(b)}},
                    {!old(b), loc(0, true), loc(0)}};
    Canonicalizer canon;
    const Aig out = must(canon.run(g, std::span(&rep, 1)));
    CHECK(out.num_ands() == 0);
    CHECK((out.pos == std::vector<Lit>{5, 1, 0}));
  }
  // Reuse of a node above the root, and a cross-replacement cycle: A is
  // replaced by X (which reads B), B by Y (which reads A). All of A, B, X, Y
  // are a&b&c. One replacement must be dropped; the result stays equivalent.
  {
    Aig g = Aig::with_inputs(3);
    const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
    const Lit n5 = g.add_and(a, b);
    const Lit ra = g.add_and(n5, c);   // 6
    const Lit n7 = g.add_and(b, c);
    const Lit rb = g.add_and(a, n7);   // 8
    const Lit x = g.add_and(rb, a);    // 9, reads B
    const Lit y = g.add_and(ra, b);    // 10, reads A
    g.add_po(x);
    g.add_po(y);
    g.add_po(ra);
    g.add_po(rb);
    const Replacement rep_a{{lit_id(ra)}, {}, {old(x)}};
    const Replacement rep_b{{lit_id(rb)}, {}, {old(y)}};
    Canonicalizer canon;
    {  // only A -> X: acyclic forward reuse
      const Aig out = must(canon.run(g, std::vector<Replacement>{rep_a}));
      CHECK(canon.dropped() == 0);
      CHECK_OK(check_canonical(out));
      CHECK(truth_tables(out) == truth_tables(g));
      CHECK(must(canonicalize(out)) == out);
    }
    for (const auto& reps : {std::vector<Replacement>{rep_a, rep_b},
                             std::vector<Replacement>{rep_b, rep_a}}) {
      const Aig out = must(canon.run(g, reps));
      CHECK(canon.dropped() == 1);
      CHECK_OK(check_canonical(out));
      CHECK(truth_tables(out) == truth_tables(g));
      CHECK(must(canonicalize(out)) == out);
    }
  }
  // Same cycle with a two-root replacement (B and its duplicate B2 both
  // become Y, with a shared local AND that nobody needs).
  {
    Aig g = Aig::with_inputs(3);
    const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
    const Lit n5 = g.add_and(a, b);
    const Lit ra = g.add_and(n5, c);
    const Lit n7 = g.add_and(b, c);
    const Lit rb = g.add_and(a, n7);
    const Lit rb2 = g.add_and(n7, a);
    const Lit x = g.add_and(rb2, a);   // reads B2
    const Lit y = g.add_and(ra, b);    // reads A
    for (Lit l : {x, y, ra, rb, rb2}) g.add_po(l);
    const Replacement rep_a{{lit_id(ra)}, {}, {old(x)}};
    const Replacement rep_b{{lit_id(rb), lit_id(rb2)}, {{old(b), old(c)}}, {old(y), old(y)}};
    Canonicalizer canon;
    for (const auto& reps : {std::vector<Replacement>{rep_a, rep_b},
                             std::vector<Replacement>{rep_b, rep_a}}) {
      const Aig out = must(canon.run(g, reps));
      CHECK(canon.dropped() >= 1);
      CHECK_OK(check_canonical(out));
      CHECK(truth_tables(out) == truth_tables(g));
    }
  }
  // Malformed descriptions.
  {
    Aig g = Aig::with_inputs(2);
    const Lit n3 = g.add_and(g.pi_lit(0), g.pi_lit(1));
    const Lit n4 = g.add_and(n3, g.pi_lit(1));
    g.add_po(n4);
    auto bad = [&](std::vector<Replacement> reps) {
      auto r = canonicalize(g, reps);
      return !r && r.error().code == ErrorCode::kInvalidReplacement;
    };
    const NodeId r3 = lit_id(n3), r4 = lit_id(n4);
    CHECK(bad({{{1}, {}, {old(0)}}}));                           // root is a PI
    CHECK(bad({{{9}, {}, {old(0)}}}));                           // root out of range
    CHECK(bad({{{r4}, {}, {}}}));                                // outputs missing
    CHECK(bad({{{}, {}, {}}}));                                  // no roots
    CHECK(bad({{{r4}, {}, {old(2)}}, {{r4}, {}, {old(4)}}}));    // replaced twice
    // Reusing a node above the root is fine; here it depends on the root, so
    // the replacement is dropped as a cycle and the graph is just canonicalized.
    {
      Canonicalizer c;
      auto r = c.run(g, std::vector<Replacement>{{{r3}, {}, {old(n4)}}});
      CHECK(r.has_value()); if (r) { CHECK(*r == must(canonicalize(g))); }
      CHECK(c.dropped() == 1);
    }
    CHECK(bad({{{r3}, {}, {old(n3)}}}));                         // root outputs itself
    CHECK(bad({{{r3}, {{old(2), old(n3)}}, {loc(0)}}}));         // via local
    CHECK(bad({{{r4}, {{loc(0), old(2)}}, {loc(0)}}}));          // self reference
    CHECK(bad({{{r4}, {{loc(1), old(2)}, {old(2), old(4)}}, {loc(0)}}}));  // forward
    CHECK(bad({{{r4}, {}, {loc(0)}}}));                          // missing local
    CHECK(bad({{{r4}, {{old(2), old(make_lit(40))}}, {loc(0)}}}));    // bad old index
    // Root's own old fanins below the root are fine.
    CHECK(canonicalize(g, std::vector<Replacement>{{{r4}, {}, {old(n3)}}}));
  }
}

}  // namespace

int main() {
  hand_cases();
  hash_tag_collision();
  replacements();
  random_dags();
  return finish("test_canon");
}
