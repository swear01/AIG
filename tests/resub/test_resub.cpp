// Test exact resubstitution fixtures at each insertion budget.
#include <cstdint>

#include "aig/canon.hpp"
#include "resub/resub.hpp"
#include "test_util.hpp"

namespace {

using namespace aig;

Lit add_or(Aig& g, Lit a, Lit b) {
  return lit_not(g.add_and(lit_not(a), lit_not(b)));
}

Aig reuse_literal() {
  Aig g = Aig::with_inputs(2);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1);
  const Lit left = g.add_and(a, b), right = g.add_and(a, lit_not(b));
  const Lit root = add_or(g, left, right);
  g.add_po(root);
  g.add_po(lit_not(root));
  return g;
}

Aig add_one_and() {
  Aig g = Aig::with_inputs(3);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
  const Lit ac = g.add_and(a, c), bc = g.add_and(b, c);
  const Lit anc = g.add_and(a, lit_not(c)), bnc = g.add_and(b, lit_not(c));
  const Lit left = g.add_and(ac, bc), right = g.add_and(anc, bnc);
  g.add_po(add_or(g, left, right));
  return g;
}

Aig reuse_side_divisor() {
  Aig g = Aig::with_inputs(3);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
  const Lit ab = g.add_and(a, b), ac = g.add_and(a, c);
  g.add_po(add_or(g, ab, ac));
  // This side divisor remains live independently and starts after the root.
  g.add_po(add_or(g, b, c));
  return g;
}

Aig add_two_ands() {
  Aig g = Aig::with_inputs(3);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
  const Lit left = g.add_and(a, c);
  const Lit not_a_b = g.add_and(lit_not(a), b);
  const Lit right = g.add_and(not_a_b, c);
  g.add_po(add_or(g, left, right));
  return g;
}

void check_round(ResubEngine& engine, const Aig& raw, std::uint32_t budget,
                 std::uint32_t ands, std::uint32_t leaves = 8) {
  auto graph = canonicalize(raw);
  CHECK_OK(graph);
  if (!graph) return;

  const auto bound = depth(*graph);
  auto result = engine.round(*graph, bound, {.max_leaves = leaves, .max_new_nodes = budget});
  CHECK_OK(result);
  if (!result) return;

  CHECK_OK(check_topological(*result));
  CHECK_OK(check_canonical(*result));
  CHECK(result->num_ands() == ands);
  CHECK(depth(*result) <= bound);
  CHECK(test::truth_tables(*result) == test::truth_tables(*graph));
  auto again = canonicalize(*result);
  CHECK(again && *again == *result);
}

Aig wide_window() {
  Aig g = Aig::with_inputs(12);
  Lit base = g.pi_lit(0);
  for (std::uint32_t i = 1; i < 11; ++i) base = g.add_and(base, g.pi_lit(i));
  g.add_po(base);
  const Lit x = g.pi_lit(11);
  const Lit left = g.add_and(base, x), right = g.add_and(base, lit_not(x));
  g.add_po(add_or(g, left, right));
  return g;
}

void check_zero_gain(ResubEngine& engine) {
  Aig raw = Aig::with_inputs(3);
  const Lit a = raw.pi_lit(0), b = raw.pi_lit(1), c = raw.pi_lit(2);
  const Lit ab = raw.add_and(a, b), ac = raw.add_and(a, c);
  raw.add_po(ab);
  raw.add_po(ac);
  raw.add_po(raw.add_and(ab, ac));

  auto graph = canonicalize(raw);
  CHECK_OK(graph);
  if (!graph) return;
  const auto bound = depth(*graph);
  auto positive = engine.round(*graph, bound);
  auto with_zero = engine.round(*graph, bound, {.zero_gain = true});
  CHECK_OK(positive);
  CHECK_OK(with_zero);
  if (!positive || !with_zero) return;

  CHECK(*positive == *graph);
  CHECK(*with_zero != *graph);
  CHECK(with_zero->num_ands() == graph->num_ands());
  CHECK(depth(*with_zero) <= bound);
  CHECK(test::truth_tables(*with_zero) == test::truth_tables(*graph));
  CHECK_OK(check_canonical(*with_zero));
}

void check_parallel() {
  constexpr std::uint32_t cones = 2048;
  Aig g = Aig::with_inputs(cones * 2);
  for (std::uint32_t i = 0; i < cones; ++i) {
    const Lit a = g.pi_lit(i * 2), b = g.pi_lit(i * 2 + 1);
    const Lit left = g.add_and(a, b), right = g.add_and(a, lit_not(b));
    g.add_po(add_or(g, left, right));
  }
  auto graph = canonicalize(g);
  CHECK_OK(graph);
  if (!graph) return;
  ResubEngine engine(4);
  auto result = engine.round(*graph, 2, {.max_leaves = 8, .max_new_nodes = 0});
  CHECK_OK(result);
  if (!result) return;
  CHECK_OK(check_canonical(*result));
  CHECK(result->num_ands() == 0);
  CHECK(depth(*result) == 0);
  CHECK(result->num_pos() == cones);
  if (result->num_pos() != cones) return;
  for (std::uint32_t i = 0; i < cones; ++i) CHECK(result->pos[i] == graph->pi_lit(i * 2));
}

}  // namespace

int main() {
  using namespace aig;
  ResubEngine engine(1);
  check_round(engine, reuse_literal(), 0, 0);
  check_round(engine, add_one_and(), 0, 7);
  check_round(engine, add_one_and(), 1, 1);
  check_round(engine, reuse_side_divisor(), 1, 2);
  check_round(engine, add_two_ands(), 1, 4);
  check_round(engine, add_two_ands(), 2, 2);
  check_round(engine, wide_window(), 0, 10, 12);
  check_zero_gain(engine);

  auto graph = canonicalize(reuse_literal());
  CHECK_OK(graph);
  if (graph) CHECK_ERR(engine.round(*graph, 1, {}), ErrorCode::kInvalidGraph);
  check_parallel();
  return test::finish("test_resub");
}
