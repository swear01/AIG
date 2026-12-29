// A second opinion for the tests of the CPU search: evaluates circuits one input assignment at a
// time and shares no code with the simulators of the search.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <vector>

#include "aig/aig.hpp"

namespace reference {

using Bits = std::vector<bool>;

// The value of every node for every assignment, by node.
inline std::vector<Bits> values(const aig::Aig& net) {
  const std::size_t rows = std::size_t{1} << net.num_pis;
  std::vector<Bits> value(net.num_nodes(), Bits(rows));
  for (std::size_t row = 0; row < rows; ++row)
    for (aig::NodeId k = 1; k < net.num_nodes(); ++k)
      if (k <= net.num_pis) {
        value[k][row] = row >> (k - 1) & 1;
      } else {
        const aig::Lit x = net.fanin0[k], y = net.fanin1[k];
        value[k][row] = value[x >> 1][row] != (x & 1) && value[y >> 1][row] != (y & 1);
      }
  return value;
}

inline Bits output(const aig::Aig& net, const std::vector<Bits>& value, std::size_t o) {
  Bits t = value[net.pos[o] >> 1];
  if (net.pos[o] & 1) t.flip();
  return t;
}

inline bool same_function(const aig::Aig& a, const aig::Aig& b) {
  if (a.num_pis != b.num_pis || a.pos.size() != b.pos.size()) return false;
  const std::vector<Bits> x = values(a), y = values(b);
  for (std::size_t o = 0; o < a.pos.size(); ++o)
    if (output(a, x, o) != output(b, y, o)) return false;
  return true;
}

// Gates that an output needs.
inline std::size_t used_gates(const aig::Aig& net) {
  std::vector<bool> used(net.num_nodes(), false);
  for (aig::Lit x : net.pos) used[x >> 1] = true;
  std::size_t n = 0;
  for (std::size_t k = net.num_nodes(); k-- > net.first_and();)
    if (used[k]) {
      ++n;
      used[net.fanin0[k] >> 1] = true;
      used[net.fanin1[k] >> 1] = true;
    }
  return n;
}

}  // namespace reference
