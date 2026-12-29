// The time limit is a regression guard against enumerating billions of pairs.
#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#include "cpu/balance.hpp"

int main() {
  using namespace aig;
  constexpr unsigned width = 65536;
  Aig chain = Aig::with_inputs(width);
  Lit x = chain.pi_lit(0);
  for (unsigned i = 1; i < width; ++i) x = chain.add_and(chain.pi_lit(i), x);
  chain.add_po(x);
  std::mt19937_64 rng(1);
  std::uint64_t work = 0;
  const auto net = cpu::balance(chain, rng, work);
  if (net.num_pis != width || net.num_ands() != width - 1 || depth(net) != 16 ||
      net.pos.size() != 1 || lit_is_complement(net.pos.front()))
    return 1;
  // Exactly one use of each node, no constant or inversions: the same conjunction.
  std::vector<unsigned> uses(net.num_nodes());
  ++uses[lit_id(net.pos.front())];
  for (auto k = net.first_and(); k < net.num_nodes(); ++k)
    for (Lit y : {net.fanin0[k], net.fanin1[k]}) {
      if (lit_is_complement(y)) return 1;
      ++uses[lit_id(y)];
    }
  return uses[0] || !std::all_of(uses.begin() + 1, uses.end(), [](auto n) { return n == 1; });
}
