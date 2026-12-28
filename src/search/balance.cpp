#include "search/balance.hpp"

#include <algorithm>
#include <unordered_map>
#include <vector>

namespace aig::search {

Aig balance(const Aig& net, std::mt19937_64& rng, std::uint64_t& work) {
  const std::size_t n = net.num_nodes();
  std::vector<int> users(n, 0);
  std::vector<char> inverted(n, 0), needed(n, 0), root(n, 0);
  for (Lit x : net.pos) needed[lit_id(x)] = root[lit_id(x)] = 1;
  for (std::size_t k = n; k-- > net.first_and();) {
    if (!needed[k]) continue;
    for (Lit x : {net.fanin0[k], net.fanin1[k]}) {
      needed[lit_id(x)] = 1;
      ++users[lit_id(x)];
      if (x & 1) inverted[lit_id(x)] = 1;
    }
  }
  // A gate inside a tree has one use, as it is.
  for (std::size_t k = net.first_and(); k < n; ++k)
    if (users[k] != 1 || inverted[k]) root[k] = 1;

  Aig result = Aig::with_inputs(net.num_pis);
  std::vector<int> level(net.first_and(), 0);
  std::vector<Lit> made(n, 0);
  for (NodeId k = 0; k < net.first_and(); ++k) made[k] = make_lit(k);
  std::unordered_map<std::uint64_t, NodeId> gates;
  gates.reserve(n);
  const auto key = [](Lit x, Lit y) {
    return static_cast<std::uint64_t>(std::max(x, y)) << 32 | std::min(x, y);
  };
  const auto conjunction = [&](Lit x, Lit y) {
    if (x == y) return x;
    if (x == lit_not(y) || x == kLitFalse || y == kLitFalse) return kLitFalse;
    if (x == kLitTrue) return y;
    if (y == kLitTrue) return x;
    const auto [at, fresh] = gates.try_emplace(key(x, y), 0);
    if (!fresh) return make_lit(at->second);
    const Lit made_now = result.add_and(std::min(x, y), std::max(x, y));
    at->second = lit_id(made_now);
    level.push_back(1 + std::max(level[lit_id(x)], level[lit_id(y)]));
    return made_now;
  };
  std::vector<Lit> parts, stack;
  std::uint64_t looked = 0;
  for (NodeId k = net.first_and(); k < n; ++k) {
    if (!needed[k] || !root[k]) continue;
    parts.clear();
    stack.assign({net.fanin0[k], net.fanin1[k]});
    while (!stack.empty()) {
      const Lit x = stack.back();
      stack.pop_back();
      const NodeId id = lit_id(x);
      if (id >= net.first_and() && !root[id]) {
        stack.push_back(net.fanin0[id]);
        stack.push_back(net.fanin1[id]);
      } else {
        parts.push_back(made[id] ^ (x & 1));
      }
    }
    std::sort(parts.begin(), parts.end());
    parts.erase(std::unique(parts.begin(), parts.end()), parts.end());
    for (std::size_t i = parts.size(); i > 1; --i) std::swap(parts[i - 1], parts[rng() % i]);
    // Latest first; the two at the end are joined.
    const auto later = [&](Lit x, Lit y) { return level[lit_id(x)] > level[lit_id(y)]; };
    std::stable_sort(parts.begin(), parts.end(), later);
    while (parts.size() > 1) {
      // Any part as early as the second one may take its place; prefer a gate that exists.
      const std::size_t last = parts.size() - 1;
      const int second = level[lit_id(parts[last - 1])];
      std::size_t from = last - 1;
      while (from > 0 && level[lit_id(parts[from - 1])] == second) --from;
      const bool level_first = level[lit_id(parts[last])] == second;
      bool found = false;
      for (std::size_t i = last; !found && i > from; --i) {
        if (i != last && !level_first) break;
        for (std::size_t j = i; !found && j-- > from;) {
          ++looked;
          if (!gates.contains(key(parts[i], parts[j]))) continue;
          std::swap(parts[j], parts[last - 1]);
          if (i != last) std::swap(parts[i == last - 1 ? j : i], parts[last]);
          found = true;
        }
        if (last - i > 8) break;
      }
      const Lit x = parts[last], y = parts[last - 1];
      parts.resize(last - 1);
      const Lit z = conjunction(x, y);
      parts.insert(std::upper_bound(parts.begin(), parts.end(), z, later), z);
    }
    made[k] = parts[0];
  }
  for (Lit x : net.pos) result.add_po(made[lit_id(x)] ^ (x & 1));
  work += 60 * n + 20 * looked;
  return result;
}

}  // namespace aig::search
