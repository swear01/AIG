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

int main() {
  std::mt19937_64 rng(2026);
  RewriteEngine engine;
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
