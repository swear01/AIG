// End-to-end round on small random graphs: function preserved (full truth
// tables), depth within D, AND count never increases, and the result is a
// fixed point of the canonicalizer.
#include <print>
#include <random>

#include "aig/aig.hpp"
#include "aig/canon.hpp"
#include "rewrite/rewrite.hpp"
#include "test_util.hpp"

using namespace aig;

namespace {

void revisit_after_commit(RewriteEngine& engine) {
  auto original = Aig::with_inputs(6);
  const auto a = original.pi_lit(0), b = original.pi_lit(2);
  const auto c = original.pi_lit(3), d = original.pi_lit(4);
  const auto neither = original.add_and(lit_not(b), lit_not(c));
  const auto choice = original.add_and(lit_not(a), lit_not(neither));
  const auto shared = original.add_and(d, choice);
  const auto x = original.add_and(lit_not(a), shared);
  const auto y = original.add_and(d, x);
  original.pos = {x, y};

  const auto bound = depth(original) + 1;
  RewriteStats stats;
  auto result = engine.round(original, bound, &stats, true);
  CHECK_OK(result);
  if (!result) return;
  // The first snapshot can remove only one redundant AND.
  CHECK(result->num_ands() == 3);
  CHECK(stats.eval.roots > original.num_ands());
  CHECK(test::truth_tables(*result) == test::truth_tables(original));
  CHECK(depth(*result) <= bound);
  auto canon = canonicalize(*result);
  CHECK(canon && *canon == *result);
}

void factor_shared_disjunction(RewriteEngine& engine) {
  auto original = canonicalize(test::disjunction_with_shared_factors());
  CHECK_OK(original);
  if (!original) return;
  const auto bound = depth(*original);
  for (int repeat = 0; repeat < 2; ++repeat) {
    auto positive = engine.round(*original, bound);
    CHECK(positive && positive->num_ands() == original->num_ands());
  }
  CHECK_ERR(engine.round(*original, bound - 1), ErrorCode::kInvalidGraph);
  auto zero_gain = engine.round(*original, bound, nullptr, true);
  CHECK(zero_gain && zero_gain->num_ands() == 9);

  RewriteStats stats;
  auto rewritten = engine.round(*original, bound, &stats, true);
  CHECK_OK(rewritten);
  if (!rewritten) return;
  CHECK(rewritten->num_ands() == 9 && stats.commit.gain_sum == 2);
  CHECK(test::truth_tables(*rewritten) == test::truth_tables(*original));
  CHECK(depth(*rewritten) <= bound);
  auto again = canonicalize(*rewritten);
  CHECK(again && *again == *rewritten);
}

}  // namespace

int main() {
  std::mt19937_64 rng(2026);
  RewriteEngine engine;
  factor_shared_disjunction(engine);
  revisit_after_commit(engine);
  std::uint64_t total_before = 0, total_after = 0, fallbacks = 0;
  for (int iter = 0; iter < 400; ++iter) {
    const std::uint32_t pis = 4 + rng() % 6;
    auto raw = test::random_aig(rng, pis, 20 + rng() % 120, 1 + rng() % 5);
    auto g = canonicalize(raw);
    CHECK_OK(g);
    if (!g) continue;
    const std::uint32_t d0 = depth(*g);
    if (d0 >= 1) CHECK_ERR(engine.round(*g, d0 - 1), ErrorCode::kInvalidGraph);
    for (std::uint32_t slack : {0u, 2u}) {
      RewriteStats st;
      auto r = engine.round(*g, d0 + slack, &st);
      CHECK_OK(r);
      if (!r) continue;
      CHECK(test::truth_tables(*r) == test::truth_tables(*g));
      CHECK(depth(*r) <= d0 + slack);
      CHECK(r->num_ands() <= g->num_ands());
      CHECK(check_canonical(*r).has_value());
      auto again = canonicalize(*r);
      CHECK(again && *again == *r);
      if (slack == 0) {
        total_before += g->num_ands();
        total_after += r->num_ands();
        fallbacks += st.commit.depth_fallback;
      }
    }
  }
  std::println("rewrite: ands {} -> {} over random graphs, {} depth fallbacks", total_before,
               total_after, fallbacks);
  CHECK(total_after < total_before);  // the library must find something
  return test::finish("test_rewrite");
}
