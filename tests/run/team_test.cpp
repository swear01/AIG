#include <random>

#include "aig/canon.hpp"
#include "cpu/team.hpp"
#include "cpu/mapper.hpp"
#include "internal.hpp"
#include "search/search.hpp"

using namespace aig;

int main() {
  cpu::Team team(4);
  std::atomic<int> visits{};
  try {
    team.run([&] {
      if (++visits == 2) throw std::runtime_error("probe");
    });
    return 3;
  } catch (const std::runtime_error&) {}
  team.run([&] { ++visits; });
  if (visits != 8) return 4;
  std::mt19937 rng(1);
  auto g = Aig::with_inputs(12);
  for (int i = 0; i < 3200; ++i) {
    auto a = Lit(2 + rng() % (2 * (g.num_nodes() - 1)));
    auto b = Lit(2 + rng() % (2 * (g.num_nodes() - 1)));
    g.add_po(g.add_and(a, b));
  }
  auto input = *canonicalize(g);
  for (auto opts : {ResubSearchOptions{12, 2}, ResubSearchOptions{12, 2, true, true, 2}}) {
    unsigned used = 0;
    auto single = run::resub(input, 0, opts);
    auto parallel = run::resub(input, 0, opts, &team, &used);
    if (used != 4 || single != parallel || depth(parallel) > depth(input) ||
        !search::equivalent(g, parallel)) return 1;
  }
  cpu::Mapper serial_map, parallel_map;
  for (int exact : {0, 2}) {
    std::uint64_t w0 = 0, w1 = 0;
    std::mt19937_64 a(42), b(42);
    cpu::Mapper::Options opts;
    opts.exact_passes = exact;
    auto single = serial_map.run(input, 0, opts, a, w0);
    cpu::Mapper::Parallel plan{team, 24, 2800, 2};
    auto parallel = parallel_map.run(input, 0, opts, b, w1, &plan);
    if (!plan.used || single != parallel || a != b || w0 != w1 ||
        !search::equivalent(g, parallel)) return 5;
    opts.noise = 0.1;
    parallel_map.run(input, 0, opts, b, w1, &plan);
    if (plan.used) return 6;
  }
  auto chain = Aig::with_inputs(12);
  Lit last = 2;
  for (unsigned i = 1; i <= 3000; ++i) last = chain.add_and(last, chain.pi_lit(i % 12));
  chain.add_po(last);
  cpu::Mapper::Parallel plan{team, 24, 2800, 2};
  std::uint64_t work = 0;
  std::mt19937_64 seed(42);
  auto mapped = parallel_map.run(chain, 0, {}, seed, work, &plan);
  if (plan.used || !search::equivalent(chain, mapped)) return 7;
  unsigned used = 0;
  auto small = Aig::with_inputs(2);
  small.add_po(small.add_and(2, 4));
  if (run::resub(small, 0, {12, 2}, &team, &used) != small || used != 1) return 2;
}
