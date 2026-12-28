// GPU fraig: classes, proofs, refutations and the depth rule, on graphs small enough to
// compare complete truth tables.
#include <algorithm>
#include <map>

#include "aig/aiger.hpp"
#include "aig/canon.hpp"
#include "gpu/rewrite.hpp"
#include "test_util.hpp"

namespace {

using namespace aig;

Lit make_or(Aig& g, Lit a, Lit b) { return lit_not(g.add_and(lit_not(a), lit_not(b))); }
Lit make_xor(Aig& g, Lit a, Lit b) {
  return make_or(g, g.add_and(a, lit_not(b)), g.add_and(lit_not(a), b));
}

struct Outcome {
  bool ok = false;
  Aig graph;
  std::vector<gpu::FraigStats> rounds;
  std::uint32_t merged = 0, refuted = 0, proved = 0;
  std::uint32_t sat_proved = 0, sat_refuted = 0, sat_open = 0;
};

// Runs fraig on the canonical form of `input` and checks what every run must keep:
// the functions of the outputs, the depth, and a canonical result.
Outcome run(const Aig& input, const gpu::FraigOptions& options = {}) {
  Outcome out;
  auto graph = canonicalize(input);
  CHECK_OK(graph);
  if (!graph) return out;
  gpu::RewriteEngine engine;
  const auto bound = depth(*graph);
  const auto result = engine.fraig(&*graph, bound, options, &out.rounds);
  CHECK_OK(result);
  if (!result) return out;
  auto snapshot = engine.download();
  CHECK_OK(snapshot);
  if (!snapshot) return out;
  out.graph = std::move(*snapshot);
  CHECK(result->ands == out.graph.num_ands());
  CHECK(result->depth == depth(out.graph));
  CHECK(depth(out.graph) <= bound);
  CHECK(out.graph.num_ands() <= graph->num_ands());
  CHECK_OK(check_canonical(out.graph));
  const auto again = canonicalize(out.graph);
  CHECK(again && *again == out.graph);
  if (input.num_pis <= 16) CHECK(test::truth_tables(out.graph) == test::truth_tables(input));
  for (const auto& round : out.rounds) {
    CHECK(round.proved + round.refuted + round.unknown == round.candidates);
    // Every pair the window proof or the SAT stage proves is merged.
    CHECK(round.merged == round.proved + round.sat_proved);
    CHECK(round.sat_calls == round.sat_proved + round.sat_refuted + round.sat_open);
    CHECK(round.sat_calls <= round.unknown);
    CHECK(round.sat_known_open <= round.unknown);
    if (!options.conflicts) CHECK(round.sat_calls == 0 && round.justified == 0);
    out.merged += round.merged;
    out.refuted += round.refuted;
    out.proved += round.proved;
    out.sat_proved += round.sat_proved;
    out.sat_refuted += round.sat_refuted;
    out.sat_open += round.sat_open;
  }
  out.ok = true;
  return out;
}

// XNOR and XOR of the same inputs, built from different products: one class whose
// members are complements of each other.
void complemented_class() {
  Aig g = Aig::with_inputs(2);
  const auto a = g.pi_lit(0), b = g.pi_lit(1);
  const auto equal = g.add_and(lit_not(g.add_and(a, lit_not(b))), lit_not(g.add_and(lit_not(a), b)));
  const auto differ = g.add_and(lit_not(g.add_and(a, b)), lit_not(g.add_and(lit_not(a), lit_not(b))));
  g.add_po(equal);
  g.add_po(differ);
  g.add_po(lit_not(differ));
  const auto out = run(g);
  if (!out.ok) return;
  CHECK(out.merged == 1);
  CHECK(out.graph.num_ands() == 3);
  // The second output now reads the complement of the first.
  CHECK(out.graph.pos[1] == lit_not(out.graph.pos[0]));
  CHECK(out.graph.pos[2] == out.graph.pos[0]);
}

// Three structures of one function and its complement in one class.
void class_of_several() {
  Aig g = Aig::with_inputs(3);
  const auto a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
  // a & (b | c), (a & b) | (a & c), and !(!a | (!b & !c)).
  const auto first = g.add_and(a, make_or(g, b, c));
  const auto second = make_or(g, g.add_and(a, b), g.add_and(a, c));
  const auto third = make_or(g, lit_not(a), g.add_and(lit_not(b), lit_not(c)));
  g.add_po(first);
  g.add_po(second);
  g.add_po(third);
  const auto out = run(g);
  if (!out.ok) return;
  CHECK(out.graph.num_ands() == 2);
  CHECK(out.graph.pos[0] == out.graph.pos[1]);
  CHECK(out.graph.pos[2] == lit_not(out.graph.pos[0]));
}

// (a & b) & (a & !b) is zero, a & (a | b) is a, and structural hashing sees neither.
void constants_and_inputs() {
  Aig g = Aig::with_inputs(3);
  const auto a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
  const auto zero = g.add_and(g.add_and(a, b), g.add_and(a, lit_not(b)));
  const auto same = g.add_and(a, make_or(g, a, b));
  g.add_po(zero);
  g.add_po(lit_not(zero));
  g.add_po(same);
  // A user of the constant folds away with it.
  g.add_po(make_or(g, zero, c));
  const auto out = run(g);
  if (!out.ok) return;
  CHECK(out.graph.num_ands() == 0);
  CHECK(out.graph.pos[0] == kLitFalse && out.graph.pos[1] == kLitTrue);
  CHECK(out.graph.pos[2] == a && out.graph.pos[3] == c);
}

// x & (x | y) equals x, an AND in its own fanin cone. The merge must not make a cycle.
void equal_to_own_fanin() {
  Aig g = Aig::with_inputs(4);
  const auto x = g.add_and(g.pi_lit(0), g.pi_lit(1));
  const auto y = g.add_and(g.pi_lit(2), g.pi_lit(3));
  const auto top = g.add_and(x, make_or(g, x, y));
  g.add_po(top);
  g.add_po(g.add_and(top, g.pi_lit(2)));
  const auto out = run(g);
  if (!out.ok) return;
  // x and its one user remain; y and the OR are gone.
  CHECK(out.graph.num_ands() == 2);
}

// A minterm of sixteen inputs looks like the constant under random patterns. The window
// reaches all sixteen inputs, so the difference is a real pattern: no merge, which ends the
// command by default, and the patterns split the class for a second round.
void refuted_pair() {
  Aig g = Aig::with_inputs(16);
  Lit minterm = g.pi_lit(0);
  for (std::uint32_t i = 1; i < 16; ++i)
    minterm = g.add_and(minterm, lit_not_cond(g.pi_lit(i), i % 3 == 0));
  g.add_po(minterm);
  auto out = run(g);
  if (!out.ok) return;
  CHECK(out.graph.num_ands() == 15);
  CHECK(out.merged == 0);
  CHECK(out.rounds.size() == 1 && out.rounds[0].candidates > 0);
  CHECK(out.rounds[0].refuted > 0 && out.rounds[0].patterns > 0);

  out = run(g, {.rounds = 2});
  if (!out.ok) return;
  CHECK(out.graph.num_ands() == 15);
  CHECK(out.merged == 0);
  CHECK(out.rounds.size() == 2);
  // Every refutation is folded into the signatures, so the second round has fewer
  // candidates. The patterns of the prefixes agree, so packed they share one position: the
  // members leave the constant's class together.
  CHECK(out.rounds.back().candidates < out.rounds.front().candidates);
}

// Two functions that differ on one of 2^16 assignments, and are not constant.
void near_miss() {
  Aig g = Aig::with_inputs(16);
  Lit minterm = g.pi_lit(1);
  for (std::uint32_t i = 2; i < 16; ++i)
    minterm = g.add_and(minterm, lit_not_cond(g.pi_lit(i), i % 2 == 0));
  const auto a = g.pi_lit(0);
  // a, and a with the one minterm added: a | (!a & minterm).
  const auto wider = make_or(g, a, g.add_and(lit_not(a), minterm));
  g.add_po(wider);
  g.add_po(a);
  const auto before = canonicalize(g);
  CHECK_OK(before);
  if (!before) return;
  // Also with windows that never reach the inputs: trying every assignment finds the one.
  for (const auto window : {256u, 4u}) {
    const auto out = run(g, {.max_window = window, .rounds = 0});
    if (!out.ok) return;
    CHECK(out.merged == 0);
    CHECK(out.graph.pos[0] != out.graph.pos[1]);
    CHECK(out.graph.num_ands() == before->num_ands());
    CHECK(out.refuted > 0);
    for (const auto& round : out.rounds) CHECK(round.unknown == 0 && round.sat_calls == 0);
  }
}

// The same parity built in two orders. No frontier inside the two structures makes them
// equal, so the only window proof is over the inputs: within the leaf limit it merges them,
// one input more and only the SAT stage proves the pair.
Aig two_parities(std::uint32_t inputs) {
  Aig g = Aig::with_inputs(inputs);
  Lit up = g.pi_lit(0), down = g.pi_lit(inputs - 1);
  for (std::uint32_t i = 1; i < inputs; ++i) {
    up = make_xor(g, up, g.pi_lit(i));
    down = make_xor(g, down, g.pi_lit(inputs - 1 - i));
  }
  g.add_po(up);
  g.add_po(down);
  return g;
}

// Pairs of parities of the given widths, on disjoint inputs, one pair per width.
Aig parity_pairs(std::initializer_list<std::uint32_t> widths) {
  std::uint32_t total = 0;
  for (const auto w : widths) total += w;
  Aig g = Aig::with_inputs(total);
  std::uint32_t first = 0;
  for (const auto w : widths) {
    Lit up = g.pi_lit(first), down = g.pi_lit(first + w - 1);
    for (std::uint32_t i = 1; i < w; ++i) {
      up = make_xor(g, up, g.pi_lit(first + i));
      down = make_xor(g, down, g.pi_lit(first + w - 1 - i));
    }
    g.add_po(up);
    g.add_po(down);
    first += w;
  }
  return g;
}

void leaf_limit() {
  {
    const auto out = run(two_parities(16));
    if (!out.ok) return;
    CHECK(out.merged == 1);
    CHECK(out.graph.num_ands() == 3 * 15);
    CHECK(out.graph.pos[0] == out.graph.pos[1]);
  }
  {
    const auto input = two_parities(17);
    auto graph = canonicalize(input);
    CHECK_OK(graph);
    if (!graph) return;
    const auto out = run(input, {.rounds = 0, .conflicts = 0});
    if (!out.ok) return;
    CHECK(out.merged == 0 && out.refuted == 0);
    CHECK(out.rounds.size() == 1 && out.rounds[0].candidates == 1);
    CHECK(out.rounds[0].unknown == 1);
    CHECK(out.graph == *graph);
  }
  {
    const auto out = run(two_parities(17));
    if (!out.ok) return;
    CHECK(out.merged == 1 && out.proved == 0 && out.sat_proved == 1);
    CHECK(out.graph.num_ands() == 3 * 16);
    CHECK(out.graph.pos[0] == out.graph.pos[1]);
  }
  // The limit is the option, not a constant of the kernel.
  for (const auto leaves : {7u, 8u}) {
    const auto out = run(two_parities(8), {.max_leaves = leaves, .conflicts = 0});
    if (!out.ok) return;
    CHECK(out.merged == (leaves == 8 ? 1u : 0u));
    CHECK(out.graph.num_ands() == (leaves == 8 ? 3u * 7 : 6u * 7));
  }
  // A window that may not expand far enough to reach the inputs proves nothing.
  {
    const auto out = run(two_parities(8), {.max_window = 8, .conflicts = 0});
    if (!out.ok) return;
    CHECK(out.merged == 0);
    CHECK(out.graph.num_ands() == 6 * 7);
  }
  // With at most K inputs, trying every assignment proves what the window cannot.
  {
    const auto out = run(two_parities(8), {.max_window = 8});
    if (!out.ok) return;
    CHECK(out.merged == 1 && out.proved == 1 && out.sat_proved == 0);
    CHECK(out.graph.num_ands() == 3 * 7);
  }
  // With more, the SAT stage does.
  {
    const auto out = run(two_parities(8), {.max_leaves = 7, .max_window = 8});
    if (!out.ok) return;
    CHECK(out.merged == 1 && out.sat_proved == 1);
    CHECK(out.graph.num_ands() == 3 * 7);
  }
}

// Pairs beyond the leaf limit and the stage's outcomes on them. Random simulation over 2^24
// assignments, with one assignment that tells a minterm from the constant.
Aig wide_minterm(std::uint32_t inputs) {
  Aig g = Aig::with_inputs(inputs);
  Lit minterm = g.pi_lit(0);
  for (std::uint32_t i = 1; i < inputs; ++i)
    minterm = g.add_and(minterm, lit_not_cond(g.pi_lit(i), i % 3 == 0));
  g.add_po(minterm);
  return g;
}

void sat_stage() {
  const std::uint32_t inputs = 24;
  std::mt19937_64 rng(11);
  std::vector<std::uint64_t> words(inputs);
  for (auto& word : words) word = rng();
  // A false pair the window cannot see across: refuted, never merged.
  {
    const auto input = wide_minterm(inputs);
    auto graph = canonicalize(input);
    CHECK_OK(graph);
    if (!graph) return;
    const auto out = run(input, {.rounds = 0});
    if (!out.ok) return;
    CHECK(out.merged == 0);
    CHECK(out.graph == *graph);
    // Every candidate is refuted: before the window proof (where justification takes the
    // minterm), by a window, by justification or by the solver.
    const auto& first = out.rounds.front();
    CHECK(first.candidates > 0 && first.pre_refuted + first.unknown > 0);
    CHECK(first.pre_refuted <= first.refuted);
    CHECK(first.refuted + first.justified + first.sat_refuted == first.candidates);
  }
  // A true pair too wide for the window: proved, merged, and the same function.
  {
    const auto input = two_parities(inputs);
    auto graph = canonicalize(input);
    CHECK_OK(graph);
    if (!graph) return;
    const auto off = run(input, {.conflicts = 0});
    if (!off.ok) return;
    CHECK(off.merged == 0 && off.graph == *graph);
    const auto out = run(input);
    if (!out.ok) return;
    CHECK(out.sat_proved == 1 && out.merged == 1);
    CHECK(out.graph.pos[0] == out.graph.pos[1]);
    CHECK(out.graph.num_ands() == 3 * (inputs - 1));
    CHECK(test::simulate(out.graph, words) == test::simulate(*graph, words));
    // One conflict is not enough for the solver: the pair stays open and the graph as is.
    const auto limited = run(input, {.conflicts = 1});
    if (!limited.ok) return;
    CHECK(limited.merged == 0 && limited.sat_open == 1);
    CHECK(limited.graph == *graph);
  }
  // The first call runs at a tenth of the limit, here 100 conflicts. The wide pair needs
  // more; it goes on to the limit only once a pair has been proved near the first limit,
  // which the narrow pair is. Alone, it stays open.
  {
    const gpu::FraigOptions options{.max_leaves = 8, .rounds = 1, .conflicts = 1000};
    const auto alone = run(parity_pairs({28}), options);
    if (!alone.ok) return;
    CHECK(alone.sat_open == 1 && alone.merged == 0);
    CHECK(alone.rounds.front().sat_escalated == 0);
    const auto both = run(parity_pairs({20, 28}), options);
    if (!both.ok) return;
    CHECK(both.sat_proved == 2 && both.merged == 2);
    CHECK(both.rounds.front().sat_escalated == 1);
  }
  // A pair left open in a round that merges another is carried through the commit, which
  // renumbers the nodes, and the next round runs it at the first level only.
  {
    const auto input = parity_pairs({16, 28});
    auto graph = canonicalize(input);
    CHECK_OK(graph);
    if (!graph) return;
    const auto out = run(input, {.conflicts = 1000});
    if (!out.ok) return;
    CHECK(out.rounds.size() >= 2);
    if (out.rounds.size() < 2) return;
    CHECK(out.rounds[0].merged == 1 && out.rounds[0].sat_open == 1);
    CHECK(out.rounds[1].sat_known_open == 1 && out.rounds[1].sat_open == 1);
    CHECK(out.rounds[1].sat_escalated == 0);
    std::mt19937_64 carry_rng(13);  // keeps `rng` for the graphs below
    std::vector<std::uint64_t> input_words(input.num_pis);
    for (auto& word : input_words) word = carry_rng();
    CHECK(test::simulate(out.graph, input_words) == test::simulate(*graph, input_words));
  }
  // A pair below the conflict limit is decided by its functions, so with no pair left open
  // one round does not depend on the CPU threads. Later rounds may: their classes fold in
  // the SAT counterexamples, and which ones a thread finds first depends on timing.
  std::uint32_t decided = 0;
  for (std::uint32_t trial = 0; trial < 6; ++trial) {
    const Aig input = test::random_aig(rng, 20 + trial, 600, 14);
    auto graph = canonicalize(input);
    CHECK_OK(graph);
    if (!graph) return;
    const auto one = run(input, {.max_leaves = 6, .rounds = 1, .threads = 1});
    const auto many = run(input, {.max_leaves = 6, .rounds = 1, .threads = 8});
    if (!one.ok || !many.ok) return;
    CHECK(one.sat_open == 0 && many.sat_open == 0);
    decided += one.sat_proved + one.sat_refuted;
    CHECK(one.graph == many.graph);
    std::vector<std::uint64_t> inputs_words(input.num_pis);
    for (auto& word : inputs_words) word = rng();
    CHECK(test::simulate(one.graph, inputs_words) == test::simulate(*graph, inputs_words));
  }
  CHECK(decided > 0);
}

// Equal as functions of internal nodes whose own support is far beyond the leaf limit.
void local_proof() {
  Aig g = Aig::with_inputs(40);
  Lit p = g.pi_lit(0), q = g.pi_lit(20), r = g.pi_lit(10);
  for (std::uint32_t i = 1; i < 20; ++i) {
    p = make_xor(g, p, g.pi_lit(i));
    q = make_xor(g, q, g.pi_lit(20 + i));
  }
  for (std::uint32_t i = 11; i < 30; ++i) r = make_xor(g, r, g.pi_lit(i));
  // p & (q | r) in two forms over the shared p, q and r.
  const auto first = g.add_and(p, make_or(g, q, r));
  const auto second = make_or(g, g.add_and(p, q), g.add_and(p, r));
  g.add_po(first);
  g.add_po(second);
  auto graph = canonicalize(g);
  CHECK_OK(graph);
  if (!graph) return;
  const auto out = run(g);
  if (!out.ok) return;
  CHECK(out.merged == 1);
  CHECK(out.graph.pos[0] == out.graph.pos[1]);
  CHECK(out.graph.num_ands() == graph->num_ands() - 3);
  // Random patterns agree with the proof on a graph too wide for a truth table.
  std::mt19937_64 rng(7);
  std::vector<std::uint64_t> words(40);
  for (auto& word : words) word = rng();
  CHECK(test::simulate(out.graph, words) == test::simulate(*graph, words));
}

// A chain and a balanced tree of one four-input AND. The chain comes first and is
// deeper, so the representative is the later, lower node.
void lower_level_representative() {
  Aig g = Aig::with_inputs(9);
  const auto a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2), d = g.pi_lit(3);
  // Distinct functions on the way, so that only the two tops are equal.
  const auto chain = g.add_and(g.add_and(g.add_and(a, c), b), d);
  const auto tree = g.add_and(g.add_and(a, b), g.add_and(c, d));
  g.add_po(chain);
  // The tree feeds a path that ends exactly at the depth of the graph. Had the chain
  // replaced the tree, this path would be one level longer.
  Lit path = tree;
  for (std::uint32_t i = 4; i < 9; ++i) path = g.add_and(path, g.pi_lit(i));
  g.add_po(path);
  auto graph = canonicalize(g);
  CHECK_OK(graph);
  if (!graph) return;
  CHECK(depth(*graph) == 7);
  // The deeper member has the lower ID.
  CHECK(lit_id(graph->pos[0]) < lit_id(graph->fanin0[lit_id(graph->pos[1])]) ||
        lit_id(graph->pos[0]) < lit_id(graph->fanin1[lit_id(graph->pos[1])]));
  const auto out = run(g);
  if (!out.ok) return;
  CHECK(out.merged == 1);
  CHECK(depth(out.graph) == 7);
  CHECK(out.graph.num_ands() == graph->num_ands() - 3);
  // The first output moved from level 3 to level 2.
  const auto levels = [&](const Aig& h, Lit lit) {
    std::vector<std::uint32_t> level(h.num_nodes(), 0);
    for (NodeId id = h.first_and(); id < h.num_nodes(); ++id)
      level[id] = 1 + std::max(level[lit_id(h.fanin0[id])], level[lit_id(h.fanin1[id])]);
    return level[lit_id(lit)];
  };
  CHECK(levels(*graph, graph->pos[0]) == 3);
  CHECK(levels(out.graph, out.graph.pos[0]) == 2);
}

// Every node function of a graph, for the complete input space, with the first value
// removed so that complements compare equal.
std::vector<std::vector<std::uint64_t>> node_functions(const Aig& g) {
  const std::uint64_t rows = std::uint64_t{1} << g.num_pis;
  const std::uint64_t words = (rows + 63) / 64;
  std::vector<std::vector<std::uint64_t>> value(g.num_nodes(), std::vector<std::uint64_t>(words));
  for (std::uint64_t w = 0; w < words; ++w) {
    for (std::uint32_t i = 0; i < g.num_pis; ++i) {
      std::uint64_t word = 0;
      for (std::uint64_t bit = 0; bit < 64; ++bit) {
        const auto row = w * 64 + bit;
        if (row < rows && ((row >> i) & 1u)) word |= std::uint64_t{1} << bit;
      }
      value[i + 1][w] = word;
    }
    const auto mask = rows - w * 64 >= 64 ? ~std::uint64_t{0}
                                           : (std::uint64_t{1} << (rows - w * 64)) - 1;
    for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) {
      const auto read = [&](Lit lit) {
        return lit_is_complement(lit) ? ~value[lit_id(lit)][w] : value[lit_id(lit)][w];
      };
      value[id][w] = read(g.fanin0[id]) & read(g.fanin1[id]) & mask;
    }
    for (NodeId id = 0; id < g.num_nodes(); ++id) value[id][w] &= mask;
  }
  for (auto& function : value) {
    if (!(function[0] & 1u)) continue;
    for (std::uint64_t w = 0; w < words; ++w) {
      const auto mask = rows - w * 64 >= 64 ? ~std::uint64_t{0}
                                             : (std::uint64_t{1} << (rows - w * 64)) - 1;
      function[w] = ~function[w] & mask;
    }
  }
  return value;
}

// With every input inside the window, the pass must find every equal pair: afterwards
// no two nodes compute the same function or its complement.
void random_graphs() {
  std::mt19937_64 rng(20261209);
  for (std::uint32_t trial = 0; trial < 24; ++trial) {
    const std::uint32_t pis = 4 + trial % 7;
    const Aig input = test::random_aig(rng, pis, 40 + 20 * (trial % 5), 6);
    const auto out = run(input, {.max_window = 1024, .rounds = 0});
    if (!out.ok) return;
    std::map<std::vector<std::uint64_t>, NodeId> seen;
    bool distinct = true;
    for (const auto& function : node_functions(out.graph)) distinct &= seen.emplace(function, 0).second;
    CHECK(distinct);
  }
}

void degenerate_graphs() {
  {
    Aig g = Aig::with_inputs(2);
    g.add_po(g.pi_lit(0));
    g.add_po(lit_not(g.pi_lit(1)));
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
    Aig g = Aig::with_inputs(2);
    g.add_po(g.add_and(g.pi_lit(0), g.pi_lit(1)));
    const auto out = run(g);
    CHECK(out.ok && out.graph.num_ands() == 1 && out.merged == 0);
  }
}

// The snapshot hand-over to and from the other passes, a second run that finds nothing,
// and rejected calls that leave the snapshot alone.
void resident_snapshot() {
  std::mt19937_64 rng(99);
  const Aig input = test::random_aig(rng, 10, 300, 12);
  auto graph = canonicalize(input);
  CHECK_OK(graph);
  if (!graph) return;
  gpu::RewriteEngine engine;
  const auto bound = depth(*graph);
  CHECK_OK(engine.balance(&*graph, bound, false));
  CHECK_OK(engine.rewrite(nullptr, bound, 1, false));
  std::vector<gpu::FraigStats> rounds;
  const auto first = engine.fraig(nullptr, bound, {.rounds = 0}, &rounds);
  CHECK_OK(first);
  if (!first) return;
  CHECK(first->depth <= bound);
  const auto second = engine.fraig(nullptr, bound, {.rounds = 0}, &rounds);
  CHECK(second && second->ands == first->ands && second->depth == first->depth);
  for (const auto& round : rounds) CHECK(round.proved == 0);

  if (first->depth) CHECK_ERR(engine.fraig(nullptr, first->depth - 1, {}), ErrorCode::kInvalidGraph);
  CHECK_ERR(engine.fraig(nullptr, bound, {.max_leaves = 17}), ErrorCode::kUnsupported);
  CHECK_ERR(engine.fraig(nullptr, bound, {.max_leaves = 1}), ErrorCode::kUnsupported);
  CHECK_ERR(engine.fraig(nullptr, bound, {.max_window = 0}), ErrorCode::kUnsupported);
  CHECK_ERR(engine.fraig(nullptr, bound, {.words = 0}), ErrorCode::kUnsupported);
  auto kept = engine.download();
  CHECK(kept && kept->num_ands() == first->ands);

  CHECK_OK(engine.refactor(nullptr, bound, 10, false));
  CHECK_OK(engine.resub(nullptr, bound, {}));
  auto result = engine.download();
  CHECK_OK(result);
  if (!result) return;
  CHECK(depth(*result) <= bound);
  CHECK_OK(check_canonical(*result));
  CHECK(test::truth_tables(*result) == test::truth_tables(input));

  gpu::RewriteEngine empty;
  CHECK_ERR(empty.fraig(nullptr, 1, {}), ErrorCode::kInvalidGraph);
  CHECK_ERR(empty.fraig(&*graph, bound - 1, {}), ErrorCode::kInvalidGraph);
  CHECK_ERR(empty.download(), ErrorCode::kInvalidGraph);
}

void no_open_candidates() {
  // Refinement can settle every pair before the CPU receives any SAT jobs.
  const auto small = read_aiger_file(AIG_GPU_FIXTURES "/fraig_collect_open.aag");
  CHECK_OK(small);
  if (small) {
    const auto out = run(*small, {.max_leaves = 2, .max_window = 1, .words = 1, .rounds = 1});
    if (out.ok) {
      CHECK(out.graph == *small);
      CHECK(out.rounds.size() == 1 && out.rounds[0].unknown > 0 && out.rounds[0].sat_calls == 0);
    }
  }

  const auto large = read_aiger_file(AIG_GPU_FIXTURES "/fraig_collect_open_3k.aig");
  CHECK_OK(large);
  if (!large) return;
  const auto out = run(*large, {.max_window = 1024, .rounds = 2, .conflicts = 100});
  if (!out.ok) return;
  std::mt19937_64 rng(20261211);
  std::vector<std::uint64_t> pi_words(large->num_pis);
  for (unsigned sweep = 0; sweep < 8; ++sweep) {
    for (auto& word : pi_words) word = rng();
    CHECK(test::simulate(out.graph, pi_words) == test::simulate(*large, pi_words));
  }
}

// A single sweep of simulation leaves many false candidates; none of them may merge.
void few_patterns() {
  std::mt19937_64 rng(5);
  for (std::uint32_t trial = 0; trial < 6; ++trial) {
    const Aig input = test::random_aig(rng, 12, 400, 10);
    const auto out = run(input, {.words = 1, .rounds = 3});
    if (!out.ok) return;
  }
}

// A chain whose members simulation cannot split from an input: n_k = n_(k-1) AND NOT(p AND
// NOT y_k), n_0 = NOT p OR z, with z and every y_k wide ANDs of their own inputs. Every
// member is false against NOT p, and a model of a member refutes every member below it.
// Whether the class head runs first or not, nothing merges, and with no pair left open the
// result does not depend on the CPU threads.
Aig false_chain(std::uint32_t members, std::uint32_t width) {
  Aig g = Aig::with_inputs(1 + (members + 1) * width);
  std::uint32_t next = 1;
  const auto wide = [&] {
    Lit all = g.pi_lit(next++);
    for (std::uint32_t i = 1; i < width; ++i) all = g.add_and(all, g.pi_lit(next++));
    return all;
  };
  const auto p = g.pi_lit(0);
  Lit chain = make_or(g, lit_not(p), wide());
  g.add_po(lit_not(p));
  for (std::uint32_t k = 0; k < members; ++k) {
    chain = g.add_and(chain, lit_not(g.add_and(p, lit_not(wide()))));
    g.add_po(chain);
  }
  return g;
}

void class_head() {
  const auto input = false_chain(300, 12);
  auto graph = canonicalize(input);
  CHECK_OK(graph);
  if (!graph) return;
  std::uint32_t heads = 0, cancelled = 0;
  for (const unsigned threads : {1u, 8u}) {
    const auto out = run(input, {.rounds = 1, .threads = threads});
    if (!out.ok) return;
    CHECK(out.merged == 0 && out.sat_open == 0);
    CHECK(out.graph == *graph);
    for (const auto& round : out.rounds) {
      heads += round.sat_heads;
      cancelled += round.sat_cancelled;
    }
  }
  // A refuted member's model refutes the members below it, so the head is worth its time,
  // and its counterexample cancels the members still waiting.
  CHECK(heads > 0 && cancelled > 0);
}

}  // namespace

// The workspace follows the work: one candidate in a four-AND graph needs a few KiB, not the
// launch width of the whole device. A smaller graph read next frees what a larger one grew.
void small_workspace() {
  Aig g = Aig::with_inputs(3);
  const auto a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2);
  const auto bc = g.add_and(b, c);
  const auto ab = g.add_and(a, b);
  g.add_po(g.add_and(a, bc));
  g.add_po(g.add_and(c, ab));
  const auto graph = canonicalize(g);
  CHECK_OK(graph);
  if (!graph) return;
  // Before, the proof workspace alone took about 500 MiB on any graph.
  constexpr std::size_t kLimit = 4u << 20;
  gpu::RewriteEngine engine;
  const auto merged = engine.fraig(&*graph, depth(*graph), {.conflicts = 0});
  CHECK(merged && merged->ands == 2);
  CHECK(engine.device_bytes() < kLimit);

  std::mt19937_64 rng(31);
  const auto large = canonicalize(test::random_aig(rng, 16, 4000, 24));
  CHECK_OK(large);
  if (!large) return;
  CHECK_OK(engine.fraig(&*large, depth(*large), {}));
  const auto held = engine.device_bytes();
  // A graph as large keeps the buffers for the next run.
  engine.reset();
  engine.fit_workspaces(large->num_nodes());
  CHECK(engine.device_bytes() == held);
  engine.reset();
  engine.fit_workspaces(graph->num_nodes());
  CHECK(engine.device_bytes() < held && engine.device_bytes() < kLimit);
  const auto again = engine.fraig(&*graph, depth(*graph), {.conflicts = 0});
  CHECK(again && again->ands == 2);
}

int main() {
  complemented_class();
  class_of_several();
  constants_and_inputs();
  equal_to_own_fanin();
  refuted_pair();
  near_miss();
  leaf_limit();
  sat_stage();
  local_proof();
  lower_level_representative();
  random_graphs();
  degenerate_graphs();
  resident_snapshot();
  no_open_candidates();
  few_patterns();
  class_head();
  small_workspace();
  return aig::test::finish("test_gpu_fraig");
}
