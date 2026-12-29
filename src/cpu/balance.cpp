#include "cpu/balance.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include <unordered_map>
#include <vector>

namespace aig::cpu {
namespace {

// Index previously built gates only when a wide tree needs partner queries.
// Extend it lazily: a circuit can have many such trees.
struct Partners {
  std::unordered_map<Lit, std::vector<Lit>> by_input;
  NodeId next;
  explicit Partners(NodeId first) : next(first) {}

  void update(const Aig& result) {
    for (; next < result.num_nodes(); ++next) {
      const Lit x = result.fanin0[next], y = result.fanin1[next];
      by_input[x].push_back(y);
      by_input[y].push_back(x);
    }
  }
};

// Equal arrivals form a stack: inserting after all ties in the sorted array
// means pushing here. Several parts may become the same literal after folding.
struct Bucket {
  std::vector<Lit> parts;
  std::unordered_map<Lit, std::set<std::size_t>> positions;

  void push(Lit x) {
    positions[x].insert(parts.size());
    parts.push_back(x);
  }
  Lit pop() {
    const Lit x = parts.back();
    parts.pop_back();
    positions.at(x).erase(parts.size());
    return x;
  }
  void swap_at(std::size_t i, std::size_t j) {
    if (parts[i] == parts[j]) return;
    auto& a = positions.at(parts[i]);
    auto& b = positions.at(parts[j]);
    a.erase(i);
    b.erase(j);
    a.insert(j);
    b.insert(i);
    std::swap(parts[i], parts[j]);
  }

  // The old backwards scan stops at the largest matching j < i. Count
  // skipped probes too, since the deterministic search clock depends on them.
  std::size_t partner(std::size_t i, const Partners& gates) const {
    const auto found = gates.by_input.find(parts[i]);
    std::size_t best = i;
    if (found == gates.by_input.end()) return best;
    for (Lit y : found->second) {
      const auto at = positions.find(y);
      if (at == positions.end()) continue;
      auto it = at->second.lower_bound(i);
      if (it != at->second.begin() && (best == i || *std::prev(it) > best))
        best = *std::prev(it);
    }
    return best;
  }
};

// Prefer the first existing pair in reverse order, trying up to ten
// leading operands. Count even skipped probes for the search clock.
template <class Find, class Swap>
void choose_pair(std::size_t last, std::size_t from, bool lone, std::uint64_t& looked,
                 Find find, Swap swap_at) {
  for (auto i = last; i > from; --i) {
    const auto j = find(i);  // i means no partner
    looked += i - (j == i ? from : j);
    if (j != i) {
      swap_at(j, last - 1);
      if (i != last) swap_at(i == last - 1 ? j : i, last);
      break;
    }
    if (lone || last - i > 8) break;
  }
}

}  // namespace

Aig balance(const Aig& net, std::mt19937_64& rng, std::uint64_t& work, const Stop& stop) {
  stop.check();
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
  Partners partners(result.first_and());
  for (NodeId k = net.first_and(); k < n; ++k) {
    if (!needed[k] || !root[k]) continue;
    stop.check();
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
    if (parts.size() > 128) {
      std::map<int, Bucket> buckets;
      for (Lit x : parts) buckets[level[lit_id(x)]].push(x);
      for (std::size_t left = parts.size(); left > 1; --left) {
        if ((left & 1023) == 0) stop.check();
        auto first = buckets.begin();
        // A lone earliest signal is mandatory. Temporarily append it to
        // the next level, in exactly the position it had in the array.
        const bool lone = first->second.parts.size() == 1;
        if (lone) {
          std::next(first)->second.push(first->second.pop());
          first = buckets.erase(first);
        }
        auto& b = first->second;
        const auto last = b.parts.size() - 1;
        partners.update(result);
        choose_pair(last, 0, lone, looked,
                    [&](auto i) { return b.partner(i, partners); },
                    [&](auto i, auto j) { b.swap_at(i, j); });
        const Lit x = b.pop(), y = b.pop();
        if (b.parts.empty()) buckets.erase(first);
        const Lit z = conjunction(x, y);
        buckets[level[lit_id(z)]].push(z);
      }
      made[k] = buckets.begin()->second.parts.back();
      continue;
    }
    // Latest first; the two at the end are joined.
    const auto later = [&](Lit x, Lit y) { return level[lit_id(x)] > level[lit_id(y)]; };
    std::stable_sort(parts.begin(), parts.end(), later);
    while (parts.size() > 1) {
      // Any part as early as the second one may take its place; prefer a gate that exists.
      const std::size_t last = parts.size() - 1;
      const int second = level[lit_id(parts[last - 1])];
      std::size_t from = last - 1;
      while (from > 0 && level[lit_id(parts[from - 1])] == second) --from;
      const auto partner = [&](std::size_t i) {
        for (std::size_t j = i; j-- > from;)
          if (gates.contains(key(parts[i], parts[j]))) return j;
        return i;
      };
      choose_pair(last, from, level[lit_id(parts[last])] != second, looked, partner,
                  [&](auto i, auto j) { std::swap(parts[i], parts[j]); });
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

}  // namespace aig::cpu
