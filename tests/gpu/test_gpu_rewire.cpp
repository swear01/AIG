#include <random>

#include "aig/canon.hpp"
#include "gpu/rewire.hpp"
#include "test_util.hpp"

namespace {

using namespace aig;

// Every option set must keep the functions, never add ANDs and never raise the depth.
void check(const Aig& input, const gpu::RewireOptions& options) {
  const auto base = canonicalize(input);
  CHECK_OK(base);
  if (!base) return;
  const auto bound = depth(*base);
  gpu::RewireReport report;
  auto out = gpu::rewire(*base, bound, options, &report);
  CHECK_OK(out);
  if (!out) return;
  CHECK_OK(check_canonical(*out));
  CHECK(out->num_ands() <= base->num_ands());
  CHECK(depth(*out) <= bound);
  CHECK(test::truth_tables(*out) == test::truth_tables(*base));
}

Aig redundant_chain() {
  // (a&b) & (a&c) & (b&c) & (a&b&c) has fanins the care set drops.
  Aig g = Aig::with_inputs(6);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2), d = g.pi_lit(3);
  const Lit ab = g.add_and(a, b), ac = g.add_and(a, c), bc = g.add_and(b, c);
  const Lit x = g.add_and(g.add_and(ab, ac), g.add_and(bc, d));
  const Lit y = g.add_and(g.add_and(ab, c), g.add_and(x, d));
  g.add_po(y);
  g.add_po(x);
  return g;
}

void random_graphs() {
  std::mt19937_64 rng(7);
  for (int i = 0; i < 24; ++i) {
    const std::uint32_t pis = 6 + static_cast<std::uint32_t>(rng() % 7);
    const std::uint32_t ands = 40 + static_cast<std::uint32_t>(rng() % 400);
    const Aig g = test::random_aig(rng, pis, ands, 1 + static_cast<std::uint32_t>(rng() % 6));
    gpu::RewireOptions o;
    o.rounds = 3;
    o.moves = 300;
    o.seed = static_cast<std::uint32_t>(i + 1);
    o.leaves = 6 + static_cast<std::uint32_t>(i % 8);
    o.window = 24 + static_cast<std::uint32_t>(rng() % 100);
    o.locality = (i % 3 == 0) ? 0 : 1 + static_cast<std::uint32_t>(i % 4);
    o.chains = 1 + static_cast<std::uint32_t>(i % 3);
    o.fanins = 4 + static_cast<std::uint32_t>(i % 6);
    check(g, o);
  }
}

}  // namespace

int main() {
  check(redundant_chain(), {.rounds = 4, .moves = 400});
  random_graphs();
  return aig::test::finish("test_gpu_rewire");
}
