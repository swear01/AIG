#include <random>

#include "aig/canon.hpp"
#include "gpu/rewrite.hpp"
#include "test_util.hpp"

namespace {

using namespace aig;

void check_snapshot(gpu::RewriteEngine& engine, const Aig& input, std::uint32_t bound,
                    std::uint32_t ands) {
  auto result = engine.download();
  CHECK_OK(result);
  if (!result) return;
  CHECK(depth(*result) <= bound);
  CHECK(result->num_ands() == ands);
  CHECK_OK(check_canonical(*result));
  CHECK(test::truth_tables(*result) == test::truth_tables(input));
  const auto again = canonicalize(*result);
  CHECK(again && *again == *result);
}

void resident_snapshot() {
  Aig input = Aig::with_inputs(3);
  const auto a = input.pi_lit(0), b = input.pi_lit(1), c = input.pi_lit(2);
  const auto ab = input.add_and(a, b), ac = input.add_and(a, c);
  input.add_po(input.add_and(ab, ac));
  // A later divisor supplies a pre-existing middle gate for the replacement.
  input.add_po(input.add_and(b, c));
  auto graph = canonicalize(input);
  CHECK_OK(graph);
  if (!graph) return;

  gpu::RewriteEngine engine;
  const auto bound = depth(*graph);
  gpu::RoundStats stats;
  const auto resubbed = engine.resub(&*graph, bound, {}, &stats);
  CHECK(resubbed && resubbed->ands == 2 && resubbed->depth <= bound);
  CHECK(stats.commit.gain_sum == 2);

  // Reusing the device snapshot must survive a rejected command and work with
  // both GPU rewrite and a larger-window resub.
  CHECK_ERR(engine.resub(nullptr, bound - 1, {}), ErrorCode::kInvalidGraph);
  CHECK_OK(engine.rewrite(nullptr, bound, 1, false));
  CHECK_OK(engine.resub(nullptr, bound, {.max_leaves = 10}));
  check_snapshot(engine, input, bound, 2);
}

void two_new_ands(std::uint32_t leaves) {
  // (a & c) | (!a & b & c) = (a | b) & c. Keep c live as a divisor
  // while its fanins make the cut wide.
  Aig input = Aig::with_inputs(leaves);
  const auto a = input.pi_lit(0), b = input.pi_lit(1);
  auto c = input.pi_lit(2);
  for (std::uint32_t i = 3; i < leaves; ++i) c = input.add_and(c, input.pi_lit(i));
  input.add_po(c);
  const auto left = input.add_and(a, c);
  const auto right = input.add_and(input.add_and(lit_not(a), b), c);
  input.add_po(lit_not(input.add_and(lit_not(left), lit_not(right))));
  auto graph = canonicalize(input);
  CHECK_OK(graph);
  if (!graph) return;

  gpu::RewriteEngine engine;
  const auto bound = depth(*graph);
  gpu::RoundStats stats;
  const auto result = engine.resub(&*graph, bound, {.max_leaves = leaves, .max_new_nodes = 2}, &stats);
  CHECK(result && result->ands == leaves - 1);
  CHECK(stats.commit.gain_sum == 2);
  check_snapshot(engine, input, bound, leaves - 1);
}

void leaf_window(std::uint32_t leaves) {
  Aig input = Aig::with_inputs(leaves + 1);
  Lit base = input.pi_lit(0);
  for (std::uint32_t i = 1; i + 1 < leaves; ++i) base = input.add_and(base, input.pi_lit(i));
  input.add_po(base);
  // Two independent absorption roots exceed the fresh buffer's one slot
  // for up to 11 leaves, so the device must replay candidate collection.
  for (auto i = leaves - 1; i <= leaves; ++i) {
    const auto x = input.pi_lit(i);
    const auto a = input.add_and(base, x), b = input.add_and(base, lit_not(x));
    input.add_po(lit_not(input.add_and(lit_not(a), lit_not(b))));
  }
  auto graph = canonicalize(input);
  CHECK_OK(graph);
  if (!graph) return;

  gpu::RewriteEngine engine;
  const auto bound = depth(*graph);
  gpu::RoundStats stats;
  const auto result = engine.resub(&*graph, bound, {.max_leaves = leaves, .max_new_nodes = 0}, &stats);
  CHECK(result && result->ands == leaves - 2);
  CHECK(stats.candidates == 2);
  CHECK(stats.commit.gain_sum == 6);
  check_snapshot(engine, input, bound, leaves - 2);
}

void sparse_wide_truth() {
  // This minterm is true in just one row. A sampled constant must not
  // eliminate a literal from its full twelve-input support.
  Aig input = Aig::with_inputs(12);
  auto output = input.pi_lit(0);
  for (std::uint32_t i = 1; i < 12; ++i)
    output = input.add_and(output, lit_not_cond(input.pi_lit(i), i % 2 != 0));
  input.add_po(output);
  auto graph = canonicalize(input);
  CHECK_OK(graph);
  if (!graph) return;

  gpu::RewriteEngine engine;
  const auto bound = depth(*graph);
  gpu::RoundStats stats;
  const auto result = engine.resub(&*graph, bound, {.max_leaves = 12, .max_new_nodes = 2}, &stats);
  CHECK(result && result->ands == 11);
  CHECK(stats.candidates == 0);
  check_snapshot(engine, input, bound, 11);
}

// Don't-care replacements chosen together must keep every output.
void odc_random() {
  std::mt19937_64 rng(20261209);
  gpu::RewriteEngine engine;
  std::uint32_t fewer = 0;
  for (std::uint32_t iteration = 0; iteration < 300; ++iteration) {
    auto graph = canonicalize(test::random_aig(rng, 8, 160, 6));
    CHECK_OK(graph);
    if (!graph || graph->num_ands() == 0) continue;
    const auto bound = depth(*graph);
    const auto expected = test::truth_tables(*graph);
    const ResubSearchOptions exact{.max_leaves = 6 + 2 * (iteration % 4),
                                   .max_new_nodes = iteration % 3};
    const auto base = engine.resub(&*graph, bound, exact);
    CHECK_OK(base);
    for (std::uint32_t levels = 1; levels <= 3; ++levels) {
      auto options = exact;
      options.odc_levels = levels;
      const auto snapshot = engine.resub(&*graph, bound, options);
      CHECK_OK(snapshot);
      if (!snapshot) continue;
      CHECK(snapshot->depth <= bound);
      auto result = engine.download();
      CHECK_OK(result);
      if (!result) continue;
      CHECK_OK(check_canonical(*result));
      CHECK(test::truth_tables(*result) == expected);
      if (base && snapshot->ands < base->ands) ++fewer;
    }
  }
  CHECK(fewer != 0);
}

}  // namespace

int main() {
  resident_snapshot();
  two_new_ands(4);
  for (std::uint32_t leaves = 8; leaves <= 12; ++leaves) {
    leaf_window(leaves);
    two_new_ands(leaves);
  }
  sparse_wide_truth();
  odc_random();
  return aig::test::finish("test_gpu_resub");
}
