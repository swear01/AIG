#include "search/balance.hpp"

#include <algorithm>
#include <unordered_map>
#include <vector>

namespace aig::search {

Aig balance(const Aig& net, std::uint64_t& work) {
  const std::size_t n = net.num_nodes();
  std::vector<int> users(n, 0);
  std::vector<std::uint8_t> root(n, 0);  // not part of the conjunction of its only user
  for (NodeId k = net.first_and(); k < n; ++k)
    for (Lit x : {net.fanin0[k], net.fanin1[k]}) {
      ++users[lit_id(x)];
      if (x & 1) root[lit_id(x)] = 1;
    }
  for (Lit x : net.pos) root[lit_id(x)] = 1;
  for (NodeId k = 0; k < n; ++k) root[k] |= k < net.first_and() || users[k] > 1;

  Aig result = Aig::with_inputs(net.num_pis);
  std::vector<int> level(net.first_and(), 0);
  std::unordered_map<std::uint64_t, Lit> known;
  known.reserve(2 * n);
  const auto key = [](Lit x, Lit y) {
    return static_cast<std::uint64_t>(std::min(x, y)) << 32 | std::max(x, y);
  };
  const auto join = [&](Lit x, Lit y) {
    const auto [at, fresh] = known.try_emplace(key(x, y), 0);
    if (fresh) {
      at->second = result.add_and(std::min(x, y), std::max(x, y));
      level.push_back(1 + std::max(level[lit_id(x)], level[lit_id(y)]));
    }
    return at->second;
  };
  std::vector<Lit> map(n, 0), leaves, open;
  for (NodeId k = 0; k < net.first_and(); ++k) map[k] = 2 * k;
  for (NodeId k = net.first_and(); k < n; ++k) {
    if (!root[k]) continue;
    leaves.clear();
    open.assign({net.fanin0[k], net.fanin1[k]});
    while (!open.empty()) {
      const Lit x = open.back();
      open.pop_back();
      if (!root[lit_id(x)]) {
        open.push_back(net.fanin0[lit_id(x)]);
        open.push_back(net.fanin1[lit_id(x)]);
      } else {
        leaves.push_back(map[lit_id(x)] ^ (x & 1));
      }
    }
    std::sort(leaves.begin(), leaves.end());
    leaves.erase(std::unique(leaves.begin(), leaves.end()), leaves.end());
    bool zero = leaves.front() == 0;
    for (std::size_t i = 1; i < leaves.size(); ++i) zero |= leaves[i] == (leaves[i - 1] ^ 1);
    if (zero) {
      map[k] = 0;
      continue;
    }
    std::erase(leaves, Lit{1});
    // Latest first; the two at the end join, or an equally early pair whose gate exists.
    std::stable_sort(leaves.begin(), leaves.end(), [&](Lit x, Lit y) {
      return level[lit_id(x)] > level[lit_id(y)];
    });
    while (leaves.size() > 1) {
      const std::size_t last = leaves.size() - 1;
      const int late = level[lit_id(leaves[last - 1])];
      std::size_t i = last - 1, j = last;
      bool found = known.contains(key(leaves[i], leaves[j]));
      for (std::size_t p = last; !found && p-- > 0 && level[lit_id(leaves[p])] == late;)
        for (std::size_t q = last; q > p; --q)
          if ((level[lit_id(leaves[last])] == late || q == last) &&
              known.contains(key(leaves[p], leaves[q]))) {
            i = p;
            j = q;
            found = true;
            break;
          }
      const Lit x = join(leaves[i], leaves[j]);
      leaves.erase(leaves.begin() + static_cast<std::ptrdiff_t>(j));
      leaves.erase(leaves.begin() + static_cast<std::ptrdiff_t>(i));
      if (std::find(leaves.begin(), leaves.end(), x) != leaves.end()) continue;
      const auto at = std::upper_bound(
          leaves.begin(), leaves.end(), x,
          [&](Lit u, Lit v) { return level[lit_id(u)] > level[lit_id(v)]; });
      leaves.insert(at, x);
    }
    map[k] = leaves.empty() ? Lit{1} : leaves.front();
  }
  for (Lit x : net.pos) result.add_po(map[lit_id(x)] ^ (x & 1));
  work += 200 * n;
  return result;
}

}  // namespace aig::search
