// Commit with fixed winner sets, compared against hand-built expected graphs
// and check that depth repair preserves compatible winners.
#include <print>
#include <vector>

#include "aig/aiger.hpp"
#include "rewrite/commit.hpp"

using namespace aig;

namespace {

int failures = 0;

#define EXPECT(cond, what)                                                  \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::println(stderr, "FAIL line {}: {} ({})", __LINE__, what, #cond); \
      ++failures;                                                           \
    }                                                                       \
  } while (0)

bool same_bytes(const Aig& a, const Aig& b) {
  auto x = write_aiger(a);
  auto y = write_aiger(b);
  return x && y && *x == *y;
}

}  // namespace

int main() {
  // Reuse of a winner's root. a b c d = nodes 1..4; U = a&b (5), A = a&c (6),
  // B = A&d (7), PO = B. A is replaced by the existing U; B "builds A&d" from
  // the old A and must end up as U&d.
  {
    Aig g = Aig::with_inputs(4);
    g.add_and(g.pi_lit(0), g.pi_lit(1));        // 5 = U
    g.add_and(g.pi_lit(0), g.pi_lit(2));        // 6 = A
    g.add_and(make_lit(6), g.pi_lit(3));        // 7 = B
    g.add_po(make_lit(7));
    std::vector<Candidate> c(2);
    c[0].root = 6;
    c[0].gain = 1;
    c[0].rep.roots = {6};
    c[0].rep.outputs = {RepRef::old_lit(make_lit(5))};
    c[1].root = 7;
    c[1].gain = 0;  // the artificial rebuild saves nothing by itself
    c[1].rep.roots = {7};
    c[1].rep.ands = {{RepRef::old_lit(make_lit(6)), RepRef::old_lit(g.pi_lit(3))}};
    c[1].rep.outputs = {RepRef::local(0)};

    Canonicalizer canon;
    const auto levels = compute_levels(g);
    const std::vector<std::uint32_t> winners{0, 1};
    CommitStats st;
    auto r = commit(canon, g, c, winners, levels, 2, &st);
    EXPECT(r.has_value(), "commit reuse");
    if (r) {
      Aig want = Aig::with_inputs(4);
      want.add_and(want.pi_lit(0), want.pi_lit(1));          // U
      want.add_and(want.pi_lit(3), make_lit(5));             // d & U
      want.add_po(make_lit(6));
      EXPECT(*r == want, "U & d literals");
      EXPECT(same_bytes(*r, want), "exported bytes");
      EXPECT(!st.depth_fallback && st.committed == 2 && st.gain_sum == 1, "stats");
    }
  }

  // Depth fallback. a b c = 1..3, A = a&b (4), B = A&c (5), PO = B, D = 2.
  // Winner A' (gain -1 only to stay consistent with the debug inequality)
  // rebuilds A as a&(a&b), giving depth 3 in the new batch. B's rebuild
  // has the same AND as before and can stay once A is restored. B is visited
  // first in the budget pass and limits the earlier A to level 1.
  {
    Aig g = Aig::with_inputs(3);
    g.add_and(g.pi_lit(0), g.pi_lit(1));  // 4
    g.add_and(make_lit(4), g.pi_lit(2));  // 5
    g.add_po(make_lit(5));
    std::vector<Candidate> c(2);
    c[0].root = 4;
    c[0].gain = -1;
    c[0].new_level = 2;
    c[0].rep.roots = {4};
    c[0].rep.ands = {{RepRef::old_lit(g.pi_lit(0)), RepRef::old_lit(g.pi_lit(1))},
                     {RepRef::old_lit(g.pi_lit(0)), RepRef::local(0)}};
    c[0].rep.outputs = {RepRef::local(1)};
    c[1].root = 5;
    c[1].gain = 0;
    c[1].new_level = 2;
    c[1].rep.roots = {5};
    c[1].rep.ands = {{RepRef::old_lit(make_lit(4)), RepRef::old_lit(g.pi_lit(2))}};
    c[1].rep.outputs = {RepRef::local(0)};

    Canonicalizer canon;
    const auto levels = compute_levels(g);
    CommitStats st;
    auto r = commit(canon, g, c, std::vector<std::uint32_t>{0, 1}, levels, 2, &st);
    EXPECT(r.has_value(), "commit fallback");
    if (r) {
      EXPECT(!st.depth_fallback && st.depth_retries == 1 && st.depth_dropped == 1 &&
                 st.committed == 1,
             "depth repair kept only B");
      EXPECT(depth(*r) == 2, "depth within D");
      auto canon_g = canonicalize(g);
      EXPECT(canon_g.has_value() && *r == *canon_g, "B's rebuild equals the original");
    }
    // Without the bound the deeper batch is accepted as is.
    CommitStats st2;
    auto r2 = commit(canon, g, c, std::vector<std::uint32_t>{0, 1}, levels, 3, &st2);
    EXPECT(r2.has_value() && !st2.depth_fallback && depth(*r2) == 3, "no fallback within D=3");
  }

  // Both K and R' fit D=2 on the old snapshot. R' reads the later K and
  // the deeper K' makes them incompatible in one batch. C' can safely
  // deepen on a separate output and should survive depth repair.
  {
    Aig g = Aig::with_inputs(5);
    const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
    const Lit d = g.pi_lit(3), e = g.pi_lit(4);
    const Lit r = g.add_and(g.add_and(b, c), a);
    const Lit k = g.add_and(a, b);
    const Lit independent = g.add_and(d, e);
    for (Lit out : {r, k, independent}) g.add_po(out);

    std::vector<Candidate> candidates(3);
    auto& reuse = candidates[0];
    reuse.root = lit_id(r);
    reuse.new_level = 2;
    reuse.rep = {{reuse.root}, {{RepRef::old_lit(k), RepRef::old_lit(c)}},
                 {RepRef::local(0)}};
    auto deepen = [](Candidate& candidate, Lit root, Lit x, Lit y) {
      candidate.root = lit_id(root);
      candidate.gain = -1;
      candidate.new_level = 2;
      candidate.rep = {{candidate.root},
                       {{RepRef::old_lit(x), RepRef::old_lit(y)},
                        {RepRef::old_lit(x), RepRef::local(0)}},
                       {RepRef::local(1)}};
    };
    deepen(candidates[1], k, a, b);
    deepen(candidates[2], independent, d, e);

    Canonicalizer canon;
    CommitStats st;
    auto result = commit(canon, g, candidates, std::vector<std::uint32_t>{0, 1, 2},
                         compute_levels(g), 2, &st);
    EXPECT(result.has_value(), "repair forward reuse");
    if (result) {
      EXPECT(st.depth_retries == 1 && st.depth_dropped == 1 && !st.depth_fallback &&
                 st.committed == 2 && st.gain_sum == -2,
             "keep both safe deepening winners");
      EXPECT(depth(*result) == 2 && check_canonical(*result).has_value(), "canonical at D=2");
      auto again = canonicalize(*result);
      EXPECT(again && *again == *result, "canon is idempotent");
    }
  }

  // Empty winner set is the identity on a canonical graph.
  {
    Aig g = Aig::with_inputs(2);
    g.add_and(g.pi_lit(0), g.pi_lit(1));
    g.add_po(make_lit(3));
    Canonicalizer canon;
    auto r = commit(canon, g, {}, {}, compute_levels(g), 1);
    EXPECT(r.has_value() && *r == g, "identity");
  }

  // Mutually dependent winners: A (-> X, which reads B) and B (-> Y, which
  // reads A). The canonicalizer drops one; stats count only the other.
  {
    Aig g = Aig::with_inputs(3);
    const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
    const Lit n5 = g.add_and(a, b);
    const Lit ra = g.add_and(n5, c);
    const Lit n7 = g.add_and(b, c);
    const Lit rb = g.add_and(a, n7);
    const Lit x = g.add_and(rb, a);
    const Lit y = g.add_and(ra, b);
    g.add_po(x);
    g.add_po(y);
    std::vector<Candidate> c2(2);
    c2[0].root = lit_id(ra);
    c2[0].gain = 1;
    c2[0].rep.roots = {lit_id(ra)};
    c2[0].rep.outputs = {RepRef::old_lit(x)};
    c2[1].root = lit_id(rb);
    c2[1].gain = 1;
    c2[1].rep.roots = {lit_id(rb)};
    c2[1].rep.outputs = {RepRef::old_lit(y)};
    Canonicalizer canon;
    CommitStats st;
    auto r = commit(canon, g, c2, std::vector<std::uint32_t>{0, 1}, compute_levels(g), 100, &st);
    EXPECT(r.has_value(), "commit cycle");
    EXPECT(st.dropped == 1 && st.committed == 1 && st.gain_sum == 1, "cycle stats");
  }

  if (failures == 0) std::println("commit ok");
  return failures == 0 ? 0 : 1;
}
