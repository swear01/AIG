#include "search/front.hpp"

#include <stdexcept>

int main() {
  using namespace aig;
  using namespace aig::search;
  Aig golden = Aig::with_inputs(4);
  const auto ab = golden.add_and(2, 4);
  golden.add_po(golden.add_and(golden.add_and(6, ab), 8));
  Aig other = Aig::with_inputs(4);
  const auto cd = other.add_and(6, 8);
  other.add_po(other.add_and(other.add_and(4, cd), 2));
  Front front;
  if (!keep(front, golden, golden) || keep(front, golden, other) ||
      front.at(3).fanin0 != golden.fanin0) return 1;
  Aig bad = other;
  bad.pos[0] ^= 1;
  try {
    keep(front, golden, bad);
    return 2;
  } catch (const std::invalid_argument&) {
    if (front.size() != 1) return 3;
  }
  Settings cfg;
  cfg.start_probability = cfg.dive_probability = 1;
  Engine rng(1, golden, cfg);
  std::map<int, double> spent;
  const Starts starts{{3, other}};
  auto selected = pick(front, starts, spent, 64, cfg, rng);
  if (selected.served_depth != 2 || selected.goal != 1 || &selected.net != &starts[0].second ||
      spent.size() != 2 || spent.at(2) != 0 || spent.at(3) != 0) return 4;
  spent[2] = 1;
  cfg.start_probability = cfg.dive_probability = 0;
  auto next = pick(front, starts, spent, 64, cfg, rng);
  if (next.served_depth != 3 || next.goal != 3 || &next.net != &front.at(3)) return 5;
  Aig balanced = Aig::with_inputs(4);
  const auto left = balanced.add_and(2, 4);
  balanced.add_po(balanced.add_and(left, balanced.add_and(6, 8)));
  if (!keep(front, golden, balanced) || front.size() != 1 || !front.contains(2)) return 6;
}
