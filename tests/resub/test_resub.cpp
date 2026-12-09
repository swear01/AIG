// Test exact resubstitution fixtures at each insertion budget.
#include <cstdint>
#include <numeric>
#include <random>

#include "aig/canon.hpp"
#include "analysis/analysis.hpp"
#include "resub/resub.hpp"
#include "search_core.hpp"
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

// n = a | b is one on every row where its only reader n & (a & c) can see it.
void check_odc_candidate() {
  Aig raw = Aig::with_inputs(3);
  const Lit a = raw.pi_lit(0), b = raw.pi_lit(1), c = raw.pi_lit(2);
  const Lit n = add_or(raw, a, b);
  raw.add_po(raw.add_and(n, raw.add_and(a, c)));
  auto graph = canonicalize(raw);
  CHECK_OK(graph);
  if (!graph) return;
  const auto& g = *graph;
  Analysis analysis;
  analyze(g, analysis);
  std::vector<std::uint32_t> begin(g.num_nodes() + 1);
  for (NodeId v = g.first_and(); v < g.num_nodes(); ++v) {
    ++begin[lit_id(g.fanin0[v]) + 1];
    ++begin[lit_id(g.fanin1[v]) + 1];
  }
  std::partial_sum(begin.begin(), begin.end(), begin.begin());
  std::vector<NodeId> fanouts(begin.back());
  auto next = begin;
  for (NodeId v = g.first_and(); v < g.num_nodes(); ++v) {
    fanouts[next[lit_id(g.fanin0[v])]++] = v;
    fanouts[next[lit_id(g.fanin1[v])]++] = v;
  }
  const resub_detail::GraphView view{g.fanin0.data(), g.fanin1.data(), analysis.fanout.data(),
                                     analysis.level.data(), analysis.rev_level.data(),
                                     begin.data(), fanouts.data(), g.first_and(),
                                     g.num_nodes()};
  // Find the AND of a | b: its fanins are the complemented inputs.
  NodeId root = 0;
  for (NodeId v = g.first_and(); v < g.num_nodes(); ++v) {
    if (lit_is_complement(g.fanin0[v]) && lit_is_complement(g.fanin1[v])) root = v;
  }
  CHECK(root != 0);
  if (root == 0) return;
  const auto bound = depth(g);
  resub_detail::RootCandidate out;
  CHECK(!resub_detail::search_root(view, root, bound, {.max_new_nodes = 0}, out));
  CHECK(resub_detail::search_root(view, root, bound, {.max_new_nodes = 0, .odc_levels = 1}, out));
  CHECK(out.output == kLitFalse && out.n_local == 0 && out.gain == 1 && !out.exact);
  // The window is the single reader, an output. The side AND a & c is read, not claimed.
  CHECK(out.n_own == 1 && out.own[0] == root);
  CHECK(out.n_zone == 1 && out.own[1] == lit_id(g.pos[0]));
  CHECK(out.n_read == 1 && out.own[2] != root && out.own[2] != out.own[1]);
}

// Don't-care replacements chosen together must keep every output.
void check_odc_random() {
  std::mt19937_64 rng(20261209);
  ResubEngine engine(4);
  std::uint32_t fewer = 0;
  for (std::uint32_t iteration = 0; iteration < 300; ++iteration) {
    auto graph = canonicalize(test::random_aig(rng, 8, 160, 6));
    CHECK_OK(graph);
    if (!graph || graph->num_ands() == 0) continue;
    const auto bound = depth(*graph);
    const auto expected = test::truth_tables(*graph);
    const ResubSearchOptions exact{.max_leaves = 6 + 2 * (iteration % 4),
                                   .max_new_nodes = iteration % 3};
    auto base = engine.round(*graph, bound, exact);
    CHECK_OK(base);
    for (std::uint32_t levels = 1; levels <= 3; ++levels) {
      auto options = exact;
      options.odc_levels = levels;
      auto result = engine.round(*graph, bound, options);
      CHECK_OK(result);
      if (!result) continue;
      CHECK_OK(check_topological(*result));
      CHECK_OK(check_canonical(*result));
      CHECK(depth(*result) <= bound);
      CHECK(test::truth_tables(*result) == expected);
      if (base && result->num_ands() < base->num_ands()) ++fewer;
    }
  }
  CHECK(fewer != 0);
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


// The sampled screen of wide windows reads its witness rows: each forces the root value it
// claims, and a root the exact search accepts always passes the screen.
void check_screen_witnesses() {
  std::mt19937_64 rng(20261210);
  std::uint32_t witnessed = 0, screened = 0, rejected = 0;
  for (std::uint32_t iteration = 0; iteration < 60; ++iteration) {
    auto graph = canonicalize(test::random_aig(rng, 16, 240, 8));
    CHECK_OK(graph);
    if (!graph || graph->num_ands() == 0) continue;
    const auto& g = *graph;
    Analysis analysis;
    analyze(g, analysis);
    std::vector<std::uint32_t> begin(g.num_nodes() + 1);
    for (NodeId v = g.first_and(); v < g.num_nodes(); ++v) {
      ++begin[lit_id(g.fanin0[v]) + 1];
      ++begin[lit_id(g.fanin1[v]) + 1];
    }
    std::partial_sum(begin.begin(), begin.end(), begin.begin());
    std::vector<NodeId> fanouts(begin.back());
    auto next = begin;
    for (NodeId v = g.first_and(); v < g.num_nodes(); ++v) {
      fanouts[next[lit_id(g.fanin0[v])]++] = v;
      fanouts[next[lit_id(g.fanin1[v])]++] = v;
    }
    const resub_detail::GraphView view{g.fanin0.data(), g.fanin1.data(), analysis.fanout.data(),
                                       analysis.level.data(), analysis.rev_level.data(),
                                       begin.data(), fanouts.data(), g.first_and(),
                                       g.num_nodes()};
    const auto bound = depth(g);
    for (NodeId root = g.first_and(); root < g.num_nodes(); ++root) {
      resub_detail::FrameStore store;
      resub_detail::Window<resub_detail::FrameStore> w(store);
      w.build(view, root, 12);
      using Divisors = resub_detail::Divisors<resub_detail::FrameStore, 4, 1, true>;
      Divisors divs(store);
      std::uint32_t rows[Divisors::kWitnesses];
      bool found[Divisors::kWitnesses];
      divs.witnesses(w, rows, found);
      for (std::uint32_t k = 0; k < Divisors::kWitnesses; ++k) {
        if (!found[k]) continue;
        ++witnessed;
        // Evaluate the cone on the row.
        std::vector<std::uint8_t> value(w.nodes + 1, 0);
        for (std::uint32_t i = 0; i < w.nl; ++i) value[w.leaf(i)] = (rows[k] >> i) & 1u;
        for (std::uint32_t i = 0; i < w.ni; ++i) {
          const auto index = w.inside(i);
          const auto a = w.fanin(index, 0), b = w.fanin(index, 1);
          value[index] = (value[a >> 1] ^ (a & 1u)) & (value[b >> 1] ^ (b & 1u));
        }
        CHECK(value[w.inside(w.ni - 1)] == (k & 1u));
      }
      for (std::uint32_t budget = 0; budget <= 2; ++budget) {
        for (const std::uint32_t levels : {0u, 2u}) {
          const ResubSearchOptions options{.max_leaves = 12, .max_new_nodes = budget,
                                           .odc_levels = levels};
          resub_detail::RootCandidate exact, sampled;
          const bool accepted = resub_detail::search_root(view, root, bound, options, exact);
          bool needs_exact = false;
          const bool passed = resub_detail::search_root<12, 1, true>(view, root, bound, options,
                                                                     sampled, &needs_exact) ||
                              needs_exact;
          CHECK(!accepted || passed);
          ++screened;
          rejected += !passed;
        }
      }
    }
  }
  CHECK(witnessed != 0);
  CHECK(rejected != 0 && rejected < screened);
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
  check_odc_candidate();
  check_odc_random();
  check_screen_witnesses();
  return test::finish("test_resub");
}
