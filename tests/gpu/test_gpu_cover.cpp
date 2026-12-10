// GPU cover: the graph rebuilt from a 4-input cut cover keeps its functions and the depth
// bound, on graphs small enough to compare complete truth tables.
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
  gpu::SopBalanceStats stats;
};

// Runs cover on the canonical form of `input` under the input depth plus `slack` and checks
// what every run must keep: the functions of the outputs, the bound and a canonical result.
Outcome run(const Aig& input, std::uint32_t slack = 0) {
  Outcome out;
  auto graph = canonicalize(input);
  CHECK_OK(graph);
  if (!graph) return out;
  out.input_depth = depth(*graph);
  const auto bound = out.input_depth + slack;
  gpu::RewriteEngine engine;
  std::vector<gpu::SopBalanceStats> rounds;
  const auto result = engine.sop_balance(&*graph, bound, {.area = true}, &rounds);
  CHECK_OK(result);
  if (!result) return out;
  auto snapshot = engine.download();
  CHECK_OK(snapshot);
  if (!snapshot) return out;
  out.graph = std::move(*snapshot);
  CHECK(result->ands == out.graph.num_ands());
  CHECK(result->depth == depth(out.graph));
  CHECK(depth(out.graph) <= bound);
  CHECK_OK(check_canonical(out.graph));
  const auto again = canonicalize(out.graph);
  CHECK(again && *again == out.graph);
  if (input.num_pis <= 16) CHECK(test::truth_tables(out.graph) == test::truth_tables(input));
  CHECK(rounds.size() <= 1);
  if (!rounds.empty()) {
    out.stats = rounds.front();
    CHECK(out.stats.cover == 3);
    CHECK(out.stats.target == bound);
    CHECK(out.stats.best_depth <= bound);
    CHECK(out.stats.rebuilt <= out.stats.cost_required);
  }
  out.ok = true;
  return out;
}

// Random graphs, deep and shallow, with and without slack above the input depth.
void random_graphs() {
  std::mt19937_64 rng(20261211);
  bool rebuilt = false;
  for (std::uint32_t trial = 0; trial < 40; ++trial) {
    const std::uint32_t pis = 4 + trial % 9;
    const Aig input = test::random_aig(rng, pis, 50 + 40 * (trial % 6), 4 + trial % 20);
    const auto out = run(input, trial % 3);
    if (!out.ok) return;
    rebuilt |= out.stats.rebuilt != 0;
  }
  CHECK(rebuilt);
}

// An AND chain of eight inputs is two 4-input cuts and one AND above them: three cuts, and
// the depth stays within the chain's.
void and_chain() {
  Aig g = Aig::with_inputs(8);
  Lit chain = g.pi_lit(0);
  for (std::uint32_t i = 1; i < 8; ++i) chain = g.add_and(chain, g.pi_lit(i));
  g.add_po(chain);
  const auto out = run(g);
  if (!out.ok) return;
  CHECK(out.graph.num_ands() == 7);
  CHECK(out.stats.cost_required == 3);
}

// A parity chain: every cut is an XOR of up to four inputs, built from the library.
void parities() {
  Aig g = Aig::with_inputs(8);
  const auto x = [&](Lit a, Lit b) { return make_or(g, g.add_and(a, lit_not(b)), g.add_and(lit_not(a), b)); };
  Lit chain = g.pi_lit(0);
  for (std::uint32_t i = 1; i < 8; ++i) chain = x(chain, g.pi_lit(i));
  g.add_po(chain);
  const auto out = run(g);
  if (!out.ok) return;
  CHECK(out.stats.rebuilt != 0);
}

// Redundant logic folds into constants and leaves: (a & b) & (a & !b) is zero.
void degenerate_graphs() {
  {
    Aig g = Aig::with_inputs(2);
    g.add_po(g.pi_lit(0));
    g.add_po(kLitTrue);
    const auto out = run(g);
    CHECK(out.ok && out.graph.num_ands() == 0);
  }
  {
    Aig g = Aig::with_inputs(3);
    const auto a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
    const auto zero = g.add_and(g.add_and(a, b), g.add_and(a, lit_not(b)));
    g.add_po(g.add_and(g.add_and(zero, c), g.add_and(c, a)));
    g.add_po(make_or(g, zero, c));
    const auto out = run(g);
    CHECK(out.ok);
  }
}

// The snapshot hand-over to and from the other passes, and a bound below the depth.
void resident_snapshot() {
  std::mt19937_64 rng(7);
  const Aig input = test::random_aig(rng, 10, 400, 40);
  auto graph = canonicalize(input);
  CHECK_OK(graph);
  if (!graph) return;
  gpu::RewriteEngine engine;
  const auto bound = depth(*graph);
  CHECK_OK(engine.rewrite(&*graph, bound, 1, false));
  const auto first = engine.sop_balance(nullptr, bound, {.area = true});
  CHECK_OK(first);
  if (!first) return;
  CHECK(first->depth <= bound);
  if (first->depth)
    CHECK_ERR(engine.sop_balance(nullptr, first->depth - 1, {.area = true}), ErrorCode::kInvalidGraph);
  CHECK_OK(engine.balance(nullptr, first->depth, false));
  CHECK_OK(engine.sop_balance(nullptr, first->depth, {.area = true}));
  CHECK_OK(engine.refactor(nullptr, first->depth, 10, false));
  auto result = engine.download();
  CHECK_OK(result);
  if (!result) return;
  CHECK(depth(*result) <= first->depth);
  CHECK_OK(check_canonical(*result));
  CHECK(test::truth_tables(*result) == test::truth_tables(input));
}

}  // namespace

int main() {
  random_graphs();
  and_chain();
  parities();
  degenerate_graphs();
  resident_snapshot();
  return aig::test::finish("test_gpu_cover");
}
