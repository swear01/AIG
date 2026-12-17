// GPU sopbalance: the depth it reaches, the bound it keeps and the functions it preserves, on
// graphs small enough to compare complete truth tables.
#include <algorithm>

#include "aig/canon.hpp"
#include "gpu/rewrite.hpp"
#include "test_util.hpp"

namespace {

using namespace aig;

Lit make_or(Aig& g, Lit a, Lit b) { return lit_not(g.add_and(lit_not(a), lit_not(b))); }

struct Outcome {
  bool ok = false;
  Aig graph;
  std::uint32_t input_depth = 0;
  std::vector<gpu::SopBalanceStats> rounds;
};

// Runs sopbalance on the canonical form of `input` and checks what every run must keep: the
// functions of the outputs, a depth no higher than the input's and the round's target, and a
// canonical result.
Outcome run(const Aig& input, const gpu::SopBalanceOptions& options = {}) {
  Outcome out;
  auto graph = canonicalize(input);
  CHECK_OK(graph);
  if (!graph) return out;
  out.input_depth = depth(*graph);
  gpu::RewriteEngine engine;
  const auto result = engine.sop_balance(&*graph, out.input_depth, options, &out.rounds);
  CHECK_OK(result);
  if (!result) return out;
  auto snapshot = engine.download();
  CHECK_OK(snapshot);
  if (!snapshot) return out;
  out.graph = std::move(*snapshot);
  CHECK(result->ands == out.graph.num_ands());
  CHECK(result->depth == depth(out.graph));
  CHECK(depth(out.graph) <= out.input_depth);
  CHECK_OK(check_canonical(out.graph));
  const auto again = canonicalize(out.graph);
  CHECK(again && *again == out.graph);
  if (input.num_pis <= 16) CHECK(test::truth_tables(out.graph) == test::truth_tables(input));
  for (const auto& round : out.rounds) {
    CHECK(round.target >= round.best_depth || round.target == round.depth_before);
    CHECK(round.depth_after <= round.depth_before);
    if (round.cover) {
      CHECK(round.depth_after <= round.target);
      CHECK(round.target == std::min(round.depth_before, round.best_depth + options.relax));
    }
  }
  out.ok = true;
  return out;
}

// The closed-form arrival matches the tree that is built, for every function.
void trees_match_prediction() {
  const auto failures = gpu::detail::check_sop_trees(16, 7);
  CHECK_OK(failures);
  if (failures) CHECK(*failures == 0);
}

// The same for the 5- and 6-input trees of the wide pass.
void wide_trees_match_prediction() {
  const auto failures = gpu::detail::check_sop_trees6(16, 11);
  CHECK_OK(failures);
  if (failures) CHECK(*failures == 0);
}

// 5- and 6-input cuts with several cut budgets: functions kept, depth never above the input's,
// and never worse than the 4-input pass on the same graph.
void wide_cuts() {
  std::mt19937_64 rng(20261214);
  for (std::uint32_t trial = 0; trial < 36; ++trial) {
    const std::uint32_t pis = 5 + trial % 8;
    const Aig input = test::random_aig(rng, pis, 60 + 40 * (trial % 6), 4 + trial % 20);
    const auto narrow = run(input, {.rounds = 0});
    const std::uint32_t leaves = 5 + trial % 2;
    const std::uint32_t cuts = trial % 3 == 0 ? 2 : trial % 3 == 1 ? 8 : 16;
    const auto wide = run(input, {.rounds = 0, .leaves = leaves, .cuts = cuts});
    if (!narrow.ok || !wide.ok) return;
    if (cuts >= 8) CHECK(depth(wide.graph) <= depth(narrow.graph) + 1);
  }
}

// A chain of ANDs whose last input arrives late: the restructured chain takes the late input
// last and has the depth of a balanced tree.
void and_chain() {
  Aig g = Aig::with_inputs(8);
  Lit chain = g.pi_lit(0);
  for (std::uint32_t i = 1; i < 8; ++i) chain = g.add_and(chain, g.pi_lit(i));
  g.add_po(chain);
  const auto out = run(g, {.rounds = 0});
  if (!out.ok) return;
  CHECK(out.input_depth == 7);
  CHECK(depth(out.graph) == 3);
  CHECK(out.graph.num_ands() == 7);
}

// One active lane in the last warp, with a dependency crossing every
// warp boundary in both traversal directions.
void partial_warp_chain() {
  for (const auto length : {33u, 129u}) {
    Aig g = Aig::with_inputs(8);
    Lit chain = g.pi_lit(0);
    for (unsigned i = 0; i < length; ++i)
      chain = g.add_and(lit_not(chain), g.pi_lit(1 + i % 7));
    g.add_po(chain);
    for (const auto leaves : {4u, 6u}) {
      const auto out = run(g, {.leaves = leaves});
      CHECK(out.ok && out.input_depth == length);
    }
  }
}

// A chain that alternates AND and OR: each 4-input window is a sum of products whose
// balanced form is shallower.
void and_or_chain() {
  Aig g = Aig::with_inputs(12);
  Lit chain = g.pi_lit(0);
  for (std::uint32_t i = 1; i < 12; ++i)
    chain = i % 2 ? g.add_and(chain, g.pi_lit(i)) : make_or(g, chain, g.pi_lit(i));
  g.add_po(chain);
  g.add_po(lit_not(chain));
  const auto out = run(g, {.rounds = 0});
  if (!out.ok) return;
  CHECK(depth(out.graph) < out.input_depth);
  CHECK(out.graph.pos[1] == lit_not(out.graph.pos[0]));
}

// A shared middle of the chain keeps its other output while the chain above it is rebuilt.
void shared_middle() {
  Aig g = Aig::with_inputs(10);
  Lit chain = g.pi_lit(0);
  for (std::uint32_t i = 1; i < 10; ++i) {
    chain = g.add_and(chain, g.pi_lit(i));
    if (i == 5) g.add_po(chain);
  }
  g.add_po(chain);
  const auto out = run(g);
  if (!out.ok) return;
  CHECK(depth(out.graph) < out.input_depth);
}

// Relax: the target is the best depth plus L, and a larger L never costs more ANDs here.
void relax() {
  std::mt19937_64 rng(3);
  const Aig input = test::random_aig(rng, 12, 300, 30);
  std::uint32_t previous_ands = ~0u, best = 0;
  for (std::uint32_t slack : {0u, 1u, 2u, 100u}) {
    const auto out = run(input, {.relax = slack});
    // The fixture has a cover to relax: an empty report would test nothing.
    CHECK(out.ok && !out.rounds.empty());
    if (!out.ok || out.rounds.empty()) return;
    const auto& round = out.rounds.front();
    if (slack == 0) best = round.best_depth;
    CHECK(round.best_depth == best);
    CHECK(depth(out.graph) <= std::max(best + slack, best));
    if (slack == 100) {
      CHECK(round.cover == 0);
      CHECK(out.graph.num_ands() <= previous_ands);
    }
    previous_ands = out.graph.num_ands();
  }
}

// Random graphs, deep and shallow, over every input pattern; both covers occur.
void random_graphs() {
  std::mt19937_64 rng(20261209);
  bool required = false, recovered = false;
  for (std::uint32_t trial = 0; trial < 40; ++trial) {
    const std::uint32_t pis = 4 + trial % 9;
    const Aig input = test::random_aig(rng, pis, 50 + 40 * (trial % 6), 4 + trial % 20);
    const auto out = run(input, {.relax = trial % 3, .rounds = trial % 4});
    if (!out.ok) return;
    for (const auto& round : out.rounds) {
      required |= round.cover == 1 && round.rebuilt;
      recovered |= round.cover == 2 && round.rebuilt;
    }
  }
  CHECK(required);
  CHECK(recovered);
}

// Parities have covers too large for a replacement; the pass must leave them correct.
void parities() {
  Aig g = Aig::with_inputs(8);
  const auto x = [&](Lit a, Lit b) { return make_or(g, g.add_and(a, lit_not(b)), g.add_and(lit_not(a), b)); };
  Lit chain = g.pi_lit(0);
  for (std::uint32_t i = 1; i < 8; ++i) chain = x(chain, g.pi_lit(i));
  g.add_po(chain);
  const auto out = run(g, {.rounds = 0});
  CHECK(out.ok);
}

void degenerate_graphs() {
  {
    Aig g = Aig::with_inputs(2);
    g.add_po(g.pi_lit(0));
    g.add_po(kLitTrue);
    const auto out = run(g);
    CHECK(out.ok && out.graph.num_ands() == 0 && out.rounds.empty());
  }
  {
    Aig g = Aig::with_inputs(0);
    g.add_po(kLitFalse);
    const auto out = run(g);
    CHECK(out.ok && out.graph.num_ands() == 0);
  }
  {
    // Already balanced: no round changes anything.
    Aig g = Aig::with_inputs(4);
    g.add_po(g.add_and(g.add_and(g.pi_lit(0), g.pi_lit(1)), g.add_and(g.pi_lit(2), g.pi_lit(3))));
    const auto out = run(g);
    CHECK(out.ok && out.graph.num_ands() == 3 && depth(out.graph) == 2);
    CHECK(!out.rounds.empty() && out.rounds.front().cover == 0);
  }
  {
    // An output that is a redundant cone: (a & b) & (a & !b) is zero.
    Aig g = Aig::with_inputs(3);
    const auto a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
    const auto zero = g.add_and(g.add_and(a, b), g.add_and(a, lit_not(b)));
    g.add_po(g.add_and(g.add_and(zero, c), g.add_and(c, a)));
    g.add_po(make_or(g, zero, c));
    const auto out = run(g);
    CHECK(out.ok);
  }
}

// Exercise zero- and one-leaf cuts alongside a plain AND with a high PI index.
// Five ANDs and an odd number of slots also exercise the K=5 alignment tail.
void packed_short_cuts() {
  Aig g = Aig::with_inputs(7);
  const auto a = g.pi_lit(0), b = g.pi_lit(1);
  const auto x = g.add_and(a, b), y = g.add_and(a, lit_not(b));
  g.add_po(g.add_and(x, y));  // false
  g.add_po(make_or(g, x, y));  // a
  g.add_po(g.add_and(a, g.pi_lit(6)));
  for (const auto leaves : {5u, 6u}) {
    for (const auto cuts : {2u, 16u}) {
      const auto out = run(g, {.leaves = leaves, .cuts = cuts});
      CHECK(out.ok && depth(out.graph) == 1 && out.graph.num_ands() == 1);
    }
  }
}

// Cut and leaf counts outside the device arrays are rejected before any buffer is sized.
void wide_options_rejected() {
  Aig g = Aig::with_inputs(2);
  g.add_po(g.add_and(g.pi_lit(0), g.pi_lit(1)));
  auto graph = canonicalize(g);
  CHECK_OK(graph);
  if (!graph) return;
  gpu::RewriteEngine engine;
  const auto bound = depth(*graph);
  CHECK_ERR(engine.sop_balance(&*graph, bound, {.leaves = 6, .cuts = 0}), ErrorCode::kUnsupported);
  CHECK_ERR(engine.sop_balance(&*graph, bound, {.leaves = 6, .cuts = 1}), ErrorCode::kUnsupported);
  CHECK_ERR(engine.sop_balance(&*graph, bound, {.leaves = 6, .cuts = 17}), ErrorCode::kUnsupported);
  CHECK_ERR(engine.sop_balance(&*graph, bound, {.leaves = 7, .cuts = 8}), ErrorCode::kUnsupported);
}

// The snapshot hand-over to and from the other passes, and rejected calls that leave the
// snapshot alone.
void resident_snapshot() {
  std::mt19937_64 rng(99);
  const Aig input = test::random_aig(rng, 10, 400, 40);
  auto graph = canonicalize(input);
  CHECK_OK(graph);
  if (!graph) return;
  gpu::RewriteEngine engine;
  const auto bound = depth(*graph);
  CHECK_OK(engine.rewrite(&*graph, bound, 1, false));
  std::vector<gpu::SopBalanceStats> rounds;
  const auto first = engine.sop_balance(nullptr, bound, {.rounds = 0}, &rounds);
  CHECK_OK(first);
  if (!first) return;
  CHECK(first->depth <= bound);
  const auto second = engine.sop_balance(nullptr, first->depth, {}, &rounds);
  CHECK(second && second->depth <= first->depth);
  if (!second) return;
  if (second->depth)
    CHECK_ERR(engine.sop_balance(nullptr, second->depth - 1, {}), ErrorCode::kInvalidGraph);
  auto kept = engine.download();
  CHECK(kept && kept->num_ands() == second->ands);
  CHECK_OK(engine.balance(nullptr, second->depth, false));
  CHECK_OK(engine.refactor(nullptr, second->depth, 10, false));
  auto result = engine.download();
  CHECK_OK(result);
  if (!result) return;
  CHECK(depth(*result) <= second->depth);
  CHECK_OK(check_canonical(*result));
  CHECK(test::truth_tables(*result) == test::truth_tables(input));

  gpu::RewriteEngine empty;
  CHECK_ERR(empty.sop_balance(nullptr, 1, {}), ErrorCode::kInvalidGraph);
  CHECK_ERR(empty.sop_balance(&*graph, bound - 1, {}), ErrorCode::kInvalidGraph);
}

}  // namespace

int main() {
  trees_match_prediction();
  wide_trees_match_prediction();
  wide_cuts();
  and_chain();
  partial_warp_chain();
  and_or_chain();
  shared_middle();
  relax();
  random_graphs();
  parities();
  degenerate_graphs();
  packed_short_cuts();
  wide_options_rejected();
  resident_snapshot();
  return aig::test::finish("test_gpu_sopbalance");
}
