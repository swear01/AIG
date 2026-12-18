#include <random>

#include "aig/aiger.hpp"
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

// The last free leaf lets one branch expand. Opening either of the
// two branches sharing a and b makes the other free and exposes a conflict.
Aig reconvergent_cut() {
  Aig g = Aig::with_inputs(6);
  const auto a = g.pi_lit(4), b = g.pi_lit(5);
  const auto p = g.add_and(g.pi_lit(0), g.pi_lit(1));
  const auto q = g.add_and(g.pi_lit(2), g.pi_lit(3));
  const auto left = g.add_and(p, g.add_and(a, b));
  const auto right = g.add_and(q, g.add_and(a, lit_not(b)));
  g.add_po(g.add_and(left, right));
  return g;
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

// Exact fixtures at each insertion budget (formerly the host resub's tests).
void check_round(const Aig& raw, std::uint32_t budget, std::uint32_t ands,
                 std::uint32_t leaves = 8, bool preserve_levels = false) {
  auto graph = canonicalize(raw);
  CHECK_OK(graph);
  if (!graph) return;
  gpu::RewriteEngine engine;
  const auto bound = depth(*graph);
  const auto summary =
      engine.resub(&*graph, bound, {.max_leaves = leaves, .max_new_nodes = budget,
                                    .preserve_levels = preserve_levels});
  CHECK_OK(summary);
  if (!summary) return;
  check_snapshot(engine, *graph, bound, ands);
}

// One block is enough for this circuit. Crossing from 6 to 7 leaves
// requires the wider truth storage even when the actual cuts stay small.
void scratch_tracks_leaf_limit() {
  auto graph = canonicalize(reuse_literal());
  CHECK_OK(graph);
  if (!graph) return;
  gpu::DeviceAig source;
  gpu::DeviceAnalysis analysis;
  CHECK(gpu::upload_resident(*graph, source));
  CHECK(gpu::analyze_resident(source, analysis));
  gpu::CandidateEvaluator evaluator;
  // Grow the insertion budget in order since the evaluator reuses its buffers.
  CHECK(evaluator.run_resub_device(source, analysis, depth(*graph),
                                   {.max_leaves = 6, .max_new_nodes = 0}));
  const auto no_lists = evaluator.bytes();
  CHECK(evaluator.run_resub_device(source, analysis, depth(*graph), {.max_leaves = 6}));
  const auto one_list = evaluator.bytes();
  CHECK(evaluator.run_resub_device(source, analysis, depth(*graph),
                                   {.max_leaves = 6, .max_new_nodes = 2}));
  const auto narrow = evaluator.bytes();
  CHECK(no_lists < one_list);
  CHECK(one_list < narrow);
  CHECK(evaluator.run_resub_device(source, analysis, depth(*graph),
                                   {.max_leaves = 7, .max_new_nodes = 0}));
  const auto wide = evaluator.bytes();
  CHECK(narrow < wide);
  CHECK(evaluator.run_resub_device(source, analysis, depth(*graph), {.max_leaves = 7}));
  // Adding a gate now needs both a list and the sample rows.
  CHECK(evaluator.bytes() - wide > one_list - no_lists);
}

void repeated_outputs() {
  auto g = reuse_side_divisor();
  // The PO references count toward fanout but must not occupy AND index slots.
  // They span two full warps and part of the next one.
  for (unsigned i = 0; i < 65; ++i) g.add_po(lit_not_cond(g.pi_lit(0), i % 2));
  g.add_po(kLitTrue);
  for (auto leaves : {8u, 12u}) check_round(g, 1, 2, leaves);
}

void zero_gain() {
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
  gpu::RewriteEngine engine;
  CHECK_OK(engine.resub(&*graph, bound, {}));
  const auto positive = engine.download();
  CHECK_OK(engine.resub(&*graph, bound, {.zero_gain = true}));
  const auto with_zero = engine.download();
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

void many_cones() {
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
  gpu::RewriteEngine engine;
  CHECK_OK(engine.resub(&*graph, 2, {.max_leaves = 8, .max_new_nodes = 0}));
  const auto result = engine.download();
  CHECK_OK(result);
  if (!result) return;
  CHECK_OK(check_canonical(*result));
  CHECK(result->num_ands() == 0 && depth(*result) == 0 && result->num_pos() == cones);
  if (result->num_pos() != cones) return;
  for (std::uint32_t i = 0; i < cones; ++i) CHECK(result->pos[i] == graph->pi_lit(i * 2));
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

void empty_search_reuse() {
  auto graph = canonicalize(add_two_ands());
  CHECK_OK(graph);
  if (!graph) return;
  gpu::RewriteEngine engine;
  CHECK_OK(engine.adopt(*graph));
  const auto bound = depth(*graph);
  gpu::RoundStats stats;
  const auto search = [&](std::uint32_t limit, ResubSearchOptions options) {
    CHECK_OK(engine.resub(nullptr, limit, options, &stats));
    CHECK(stats.candidates == 0);
    CHECK(stats.eval_ns != 0);
  };

  // Narrow windows rebuild unordered fanout rows on every call.
  search(bound, {.max_leaves = 8});
  search(bound, {.max_leaves = 8});
  search(bound, {.max_leaves = 9, .preserve_levels = true});
  search(bound, {.max_leaves = 12, .preserve_levels = true});
  search(bound, {.max_leaves = 12});
  search(bound + 1, {.max_leaves = 12});
  CHECK_OK(engine.resub(nullptr, bound + 1, {.max_leaves = 12}, &stats));
  CHECK(stats.eval_ns == 0 && stats.candidates == 0 && stats.device_bytes != 0);
  check_snapshot(engine, *graph, bound, 4);

  // Changing just the insertion budget exposes a two-AND replacement.
  CHECK_OK(engine.resub(nullptr, bound + 1, {.max_leaves = 12, .max_new_nodes = 2}, &stats));
  CHECK(stats.candidates > 0);
  check_snapshot(engine, *graph, bound, 2);

  // The previous empty search cannot apply to the new snapshot.
  search(bound + 1, {.max_leaves = 12});
}

void idle_followup_depth() {
  Aig input = Aig::with_inputs(5);
  const Lit a = input.pi_lit(0), b = input.pi_lit(1), c = input.pi_lit(2);
  const Lit d = input.pi_lit(3), e = input.pi_lit(4);
  const Lit ab = input.add_and(a, b), cd = input.add_and(c, d);
  const Lit x = input.add_and(ab, cd), y = input.add_and(lit_not(x), e);
  const Lit bc = input.add_and(b, c), bcd = input.add_and(bc, d);
  input.add_po(y);
  input.add_po(input.add_and(y, e));
  input.add_po(bcd);
  input.add_po(bc);
  auto graph = canonicalize(input);
  CHECK_OK(graph);
  if (!graph) return;

  // The first batch reduces y & e to y. The follow-up leaves the graph intact.
  gpu::RewriteEngine engine;
  gpu::RoundStats stats;
  const auto first = engine.resub(&*graph, 4, {.max_leaves = 4, .max_new_nodes = 0}, &stats);
  CHECK(first && first->ands == 6 && first->depth == 3);
  CHECK(stats.commit.committed == 1 && stats.followup_committed == 0);

  // Reusing bcd to replace x by a & bcd would put y at level four.
  // Check before depth repair can hide missing reverse levels in the snapshot.
  const ResubSearchOptions options{.max_leaves = 9};
  CHECK_OK(engine.resub(nullptr, 3, options, &stats));
  CHECK(stats.candidates == 0);
  CHECK_OK(engine.resub(nullptr, 4, options, &stats));
  CHECK(stats.candidates == 1);
  check_snapshot(engine, input, 4, 4);
}

void followup_round() {
  // A chain whose stages share their carry: replacing one stage exposes the next
  // one only to a search that sees the committed graph.
  Aig input = Aig::with_inputs(3);
  const Lit d = input.pi_lit(1), e = input.pi_lit(2);
  Lit carry = input.pi_lit(0);
  for (unsigned stage = 0; stage < 300; ++stage) {
    const Lit in = stage % 2 ? e : d;
    const Lit x = add_or(input, input.add_and(carry, lit_not(in)),
                         input.add_and(lit_not(carry), in));
    carry = lit_not(input.add_and(x, lit_not(input.add_and(carry, input.add_and(in, carry)))));
  }
  input.add_po(carry);
  auto graph = canonicalize(input);
  CHECK_OK(graph);
  if (!graph) return;

  gpu::RewriteEngine engine;
  const auto bound = depth(*graph);
  gpu::RoundStats stats;
  const auto result = engine.resub(&*graph, bound, {}, &stats);
  CHECK_OK(result);
  if (!result) return;
  // Resub searches the batch's neighbourhood once.
  CHECK(stats.followup_rounds == 1 && stats.followup_committed > 0);
  check_snapshot(engine, input, bound, result->ands);
}

// Mix one-word, four-word and screened tables in short follow-up lists.
// Roots using different table widths can run concurrently on different warps.
void mixed_table_widths() {
  std::mt19937_64 rng(20261217);
  gpu::RewriteEngine engine;
  unsigned followups = 0;
  for (unsigned i = 0; i < 16; ++i) {
    auto graph = canonicalize(test::random_aig(rng, 10, 4096, 1024));
    CHECK_OK(graph);
    if (!graph) return;
    const auto bound = depth(*graph);
    for (const unsigned k : {8u, 12u}) {
      gpu::RoundStats stats;
      const auto result = engine.resub(&*graph, bound, {.max_leaves = k, .max_new_nodes = 2},
                                        &stats);
      CHECK_OK(result);
      if (!result) return;
      followups += stats.followup_rounds;
      check_snapshot(engine, *graph, bound, result->ands);
    }
  }
  CHECK(followups > 0);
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

// The pivot's AND-user row is either the last scanned row or the
// first omitted row. A separate PO reference is not an AND edge.
void fanout_scan_boundary() {
  gpu::RewriteEngine engine;
  for (unsigned users : {32u, 33u}) {
    Aig input = Aig::with_inputs(8);
    const auto pivot = input.add_and(input.pi_lit(0), input.pi_lit(1));
    input.add_po(pivot);
    for (unsigned i = 0; i < users; ++i) {
      Lit other = input.pi_lit(2);
      for (unsigned j = 0; j < 5; ++j)
        other = input.add_and(other, lit_not_cond(input.pi_lit(3 + j), (i >> j) & 1u));
      input.add_po(input.add_and(lit_not_cond(pivot, i == 32), other));
    }
    auto graph = canonicalize(input);
    CHECK_OK(graph);
    if (!graph) return;
    const auto bound = depth(*graph);
    for (unsigned levels : {0u, 2u}) {
      const auto result = engine.resub(&*graph, bound,
          {.max_leaves = 12, .max_new_nodes = 2, .odc_levels = levels});
      CHECK_OK(result);
      if (result) check_snapshot(engine, *graph, bound, result->ands);
    }
  }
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

void odc_root_fanouts() {
  const auto graph = read_aiger_file(AIG_GPU_FIXTURES "/c44_f3.aag");
  CHECK_OK(graph);
  if (!graph) return;

  const auto bound = depth(*graph);
  gpu::RewriteEngine engine;
  for (std::uint32_t levels = 1; levels <= 9; ++levels) {
    // The root has a 47-AND MFFC and three fanouts, which cannot all fit.
    const auto result = engine.resub(&*graph, bound,
        {.max_leaves = 12, .max_new_nodes = 0, .odc_levels = levels});
    CHECK_OK(result);
    if (result) check_snapshot(engine, *graph, bound, result->ands);
  }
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
  using namespace aig;
  check_round(reuse_literal(), 0, 0);
  check_round(add_one_and(), 0, 7);
  check_round(add_one_and(), 1, 1);
  check_round(reuse_side_divisor(), 1, 2);
  check_round(add_two_ands(), 1, 4);
  check_round(add_two_ands(), 2, 2);
  check_round(reconvergent_cut(), 0, 7, 4);
  check_round(reconvergent_cut(), 0, 0, 5);
  check_round(reconvergent_cut(), 0, 7, 5, true);
  check_round(wide_window(), 0, 10, 12);
  scratch_tracks_leaf_limit();
  repeated_outputs();
  zero_gain();
  many_cones();
  resident_snapshot();
  empty_search_reuse();
  idle_followup_depth();
  followup_round();
  mixed_table_widths();
  two_new_ands(4);
  for (std::uint32_t leaves = 8; leaves <= 12; ++leaves) {
    leaf_window(leaves);
    two_new_ands(leaves);
  }
  fanout_scan_boundary();
  sparse_wide_truth();
  odc_root_fanouts();
  odc_random();
  return aig::test::finish("test_gpu_resub");
}
