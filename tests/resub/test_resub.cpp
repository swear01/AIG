// Host checks of the resubstitution search the GPU resub runs per root.
#include <cstdint>
#include <numeric>
#include <random>

#include "aig/canon.hpp"
#include "analysis/analysis.hpp"
#include "resub/search_core.hpp"
#include "test_util.hpp"

namespace {

using namespace aig;

Lit add_or(Aig& g, Lit a, Lit b) {
  return lit_not(g.add_and(lit_not(a), lit_not(b)));
}

// With only two or three leaves, keep opening the deeper branch even if
// its nodes are shared and the shallow branch has a single user.
void check_early_cut_order() {
  Aig g = Aig::with_inputs(6);
  const auto a = g.add_and(g.pi_lit(0), g.pi_lit(1));
  const auto b = g.add_and(a, g.pi_lit(2));
  const auto deep = g.add_and(b, g.pi_lit(3));
  const auto shallow = g.add_and(g.pi_lit(4), g.pi_lit(5));
  const auto root = g.add_and(deep, shallow);
  g.add_po(root);
  g.add_po(deep);
  g.add_po(b);
  Analysis analysis;
  analyze(g, analysis);
  const resub_detail::GraphView view{g.fanin0.data(), g.fanin1.data(), analysis.fanout.data(),
                                     analysis.level.data(), analysis.rev_level.data(),
                                     nullptr, nullptr, g.first_and(), g.num_nodes()};
  resub_detail::Window<resub_detail::FrameStore> w(resub_detail::FrameStore{});
  w.build(view, lit_id(root), 4);
  CHECK(w.nl == 4);
  CHECK(w.find(lit_id(a)) != 0);
  CHECK(w.find(lit_id(g.pi_lit(4))) == 0);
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

// Check the pruned iterator against exhaustive enumeration, including both
// 32-bit mask boundaries and literals in either phase.
void check_pair_pruning() {
  using namespace resub_detail;
  using D = Divisors<FrameStore, 1, 1, false>;
  D divs(FrameStore{});
  auto lits = divs.factors();
  std::mt19937_64 rng(20261216);
  for (std::uint32_t i = 0; i < kMaxDivisors; ++i) {
    divs.set_truth(i + 1, D::Table{{rng()}});
    lits[i] = static_cast<std::uint16_t>(((i + 1) << 1) | (i & 1u));
  }
  const auto value = [&](std::uint32_t i) {
    return divs.phased(lits[i] >> 1, lits[i] & 1u).word[0];
  };
  for (const auto rows : {0ULL, 1ULL << 63, 0x8000000100000003ULL, ~0ULL}) {
    const auto zeros = divs.zeros_on_a_row(D::Table{{rows}}, lits, kMaxDivisors);
    for (std::uint32_t i = 0; i < kMaxDivisors; ++i) {
      std::uint32_t visits = 0, previous = i;
      PositionMask seen;
      pairs_from<1>(zeros.has(i), zeros, i + 1, kMaxDivisors,
                    [](std::uint32_t) { return true; },
                    [&](std::uint32_t j) {
                      CHECK(j > previous);
                      previous = j;
                      seen.set(j);
                      ++visits;
                      return false;
                    });
      CHECK(visits == (zeros.has(i) ? kMaxDivisors - i - 1 : zeros.count(i + 1, kMaxDivisors)));
      for (auto j = i + 1; j < kMaxDivisors; ++j) {
        if ((value(i) & value(j) & rows) == 0) CHECK(seen.has(j));
      }
    }
  }
}

// Reconstruct the old two-pass mask independently. Even when only a high
// word survives, every position must agree with the selected row: the mask
// also determines when the sampled search reaches its pair budget.
void check_zero_mask() {
  using namespace resub_detail;
  using D = Divisors<FrameStore, 2, 1, false>;
  D divs(FrameStore{});
  auto lits = divs.factors();
  std::mt19937_64 rng(42);
  for (std::uint32_t n = 0; n <= kMaxDivisors; ++n) {
    const D::Table rows{{n % 2 ? rng() : 0, n % 3 ? rng() : 0}};
    auto kept = rows;
    for (std::uint32_t i = 0; i < n; ++i) {
      divs.set_truth(i + 1, D::Table{{rng(), rng()}});
      lits[i] = static_cast<std::uint16_t>(((i + 1) << 1) | (rng() & 1u));
      const auto next = kept & divs.phased(i + 1, lits[i] & 1u);
      if (next.word[0] || next.word[1]) kept = next;
    }
    const auto mask = divs.zeros_on_a_row(rows, lits, n);
    const unsigned word = kept.word[0] ? 0 : 1;
    const auto row = kept.word[word] & -kept.word[word];
    for (std::uint32_t i = 0; i < n; ++i) {
      const auto table = divs.phased(i + 1, lits[i] & 1u);
      CHECK(mask.has(i) == ((table.word[word] & row) == 0));
    }
    CHECK(mask.count(n, kMaxDivisors) == 0);
  }
}

// An eight-bit window index plus a phase does not fit in a byte. With
// one gate the second list must encode the divisor position instead.
// The top four rows are don't-cares and must not affect classification.
void check_divisor_classification() {
  using namespace resub_detail;
  using D = Divisors<FrameStore, 1, 1, false>;
  D divs(FrameStore{});
  Window<FrameStore> w(FrameStore{});
  constexpr unsigned pos = kMaxDivisors - 1, index = kMaxWindowNodes;
  divs.divisor(pos) = index;
  w.id(index) = 1;
  const std::uint32_t levels[] = {0, 1};
  GraphView g{};
  g.level = levels;
  for (unsigned budget = 0; budget <= 2; ++budget) {
    for (unsigned bits = 0; bits < 256; ++bits) {
      std::uint32_t counts[2] = {};
      // Clear slots so a missed write cannot reuse the previous case.
      w.inner_index(0) = 0;
      divs.unates(0)[0] = divs.unates(1)[0] = 0;
      const auto hit = divs.classify(g, w, pos, D::Table{{bits}}, D::Table{{3}},
                                     D::Table{{12}}, 2, budget, counts);
      const auto expected = (bits & 15) == 3 ? D::Literal::positive
                          : (bits & 15) == 12 ? D::Literal::negative : D::Literal::none;
      CHECK(hit == expected);
      for (unsigned phase = 0; phase < 2; ++phase) {
        const auto pair = (bits >> (phase * 2)) & 3u;
        const bool eligible = budget && expected == D::Literal::none && (pair == 0 || pair == 3);
        CHECK(counts[phase] == static_cast<unsigned>(eligible));
        if (!counts[phase]) continue;
        if (budget == 1 && phase == 1)
          CHECK(w.inner_index(0) == 2 * pos + (pair == 0));
        else
          CHECK(divs.unates(phase)[0] == 2 * index + (pair == 0));
      }
    }
  }
}

// Target rows 0 and 1. The outer literals at 5 and 1 both cover the
// target, in opposite phases. The two varying literals at 4 and 2 can
// clear it together while covering row 2. Index 3 is too deep.
void check_inner_factors() {
  using namespace resub_detail;
  using D = Divisors<FrameStore, 1, 1, false>;
  D divs(FrameStore{});
  Window<FrameStore> w(FrameStore{});
  const std::uint32_t levels[] = {0, 1, 1, 2, 1, 2};
  GraphView g{};
  g.level = levels;
  const std::uint64_t bits[] = {0, 4, 6, 5, 5, 7};
  for (auto i : {5u, 4u, 1u, 3u, 2u}) {
    w.id(i) = i;
    divs.divisor(divs.count++) = static_cast<std::uint8_t>(i);
    divs.set_truth(i, D::Table{{bits[i]}});
  }
  const auto outer = divs.unates(0);
  const D::Table target{{3}};
  std::uint32_t counts[2] = {};
  for (std::uint32_t i = 0; i < divs.count; ++i) {
    const auto table = divs.truth(divs.divisor(i));
    CHECK(divs.classify(g, w, i, table, target, ~target, 3, 2, counts) == D::Literal::none);
  }
  const auto count = counts[0];
  CHECK(count == 2 && outer[0] == 10 && outer[1] == 3);
  const auto n = divs.collect_inner(g, w, 1, outer, count);
  CHECK(n == 2 && w.inner_index(0) == 4 && w.inner_index(1) == 2);
  const auto factors = divs.factors();
  const auto pairs = divs.find_factors(D::Table{{4}}, target, w, n, factors);
  CHECK(pairs == 2 && factors[0] == 8 && factors[1] == 4);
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
      using Divisors = resub_detail::Divisors<resub_detail::FrameStore,
                                              resub_detail::kScreenWords, 1, true>;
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
  check_early_cut_order();
  check_odc_candidate();
  check_pair_pruning();
  check_zero_mask();
  check_divisor_classification();
  check_inner_factors();
  check_screen_witnesses();
  return aig::test::finish("test_resub");
}
