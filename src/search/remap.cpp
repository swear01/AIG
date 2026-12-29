#include "search/remap.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <utility>

#include "cpu/sop.hpp"

namespace aig::search {
namespace {

using Table = std::uint64_t;

// Exchanges variables x < y of a table.
Table exchange(Table t, int x, int y) {
  const int shift = (1 << y) - (1 << x);
  const Table high = cpu::kMasks[x] & ~cpu::kMasks[y];  // x is 1 and y is 0
  const Table moved = (t ^ t >> shift) & high;
  return t ^ moved ^ moved << shift;
}

}  // namespace

const Remapper::Form& Remapper::form(Table table) {
  const auto [it, added] = forms_.try_emplace(table);
  Form& f = it->second;
  if (!added) return f;
  for (int phase = 0; phase < 2; ++phase) {
    const Table t = phase ? ~table : table;
    std::vector<Cube>& cubes = f.cubes[phase];
    cpu::cover(t, t, kLeaves, cubes, 64);
    int gates = std::max(0, static_cast<int>(cubes.size()) - 1);
    for (const Cube& q : cubes) gates += std::max(0, std::popcount(q.pos | q.neg) - 1);
    f.gates[phase] = gates;
  }
  return f;
}

// Joins the leaves of two cuts and expresses both tables over them.
bool Remapper::merge(const Cut& x, const Cut& y, int leaves, Cut& to) const {
  if (std::popcount(x.signature | y.signature) > leaves) return false;
  std::array<int, kLeaves> at_x{}, at_y{};
  int n = 0, i = 0, j = 0;
  while (i < x.size || j < y.size) {
    if (n == leaves) return false;
    const int a = i < x.size ? x.leaf[i] : INT_MAX, b = j < y.size ? y.leaf[j] : INT_MAX;
    to.leaf[n] = std::min(a, b);
    if (a <= b) at_x[i++] = n;
    if (b <= a) at_y[j++] = n;
    ++n;
  }
  to.size = n;
  to.signature = x.signature | y.signature;
  const auto spread = [](Table t, const std::array<int, kLeaves>& at, int size) {
    for (int v = size; v-- > 0;)
      if (at[v] != v) t = exchange(t, v, at[v]);
    return t;
  };
  to.table = spread(x.table, at_x, x.size) & spread(y.table, at_y, y.size);
  return true;
}

// Chooses the phase of a cut and estimates its arrival and area.
void Remapper::rate(Cut& cut) {
  const Form& f = form(cut.table);
  cut.arrival = INT_MAX;
  double below = 0;
  for (int i = 0; i < cut.size; ++i) below += flow_[cut.leaf[i]];
  for (int phase = 0; phase < 2; ++phase) {
    products_.clear();
    for (const Cube& q : f.cubes[phase]) {
      levels_.clear();
      for (unsigned left = q.pos | q.neg; left; left &= left - 1)
        levels_.push_back(arrival_[cut.leaf[std::countr_zero(left)]]);
      products_.push_back(cpu::tree_level(levels_));
    }
    const int arrival = cpu::tree_level(products_);
    if (arrival < cut.arrival || (arrival == cut.arrival && f.gates[phase] + below < cut.area)) {
      cut.arrival = arrival;
      cut.area = f.gates[phase] + below;
      cut.phase = phase;
    }
  }
}

Aig Remapper::run(const Aig& net, int depth, int leaves, int limit, std::mt19937_64& rng,
                  std::uint64_t& work) {
  const auto nodes = static_cast<std::size_t>(net.num_nodes());
  leaves = std::min(leaves, kLeaves);
  if (forms_.size() > (1u << 16)) forms_.clear();
  cuts_.resize(std::max(cuts_.size(), nodes));
  arrival_.assign(nodes, 0);
  flow_.assign(nodes, 0);
  users_.assign(nodes, 0);
  const auto node = [](Lit x) { return static_cast<int>(lit_id(x)); };
  for (NodeId k = net.first_and(); k < nodes; ++k)
    for (Lit x : {net.fanin0[k], net.fanin1[k]}) ++users_[node(x)];
  for (Lit x : net.pos) ++users_[node(x)];

  const auto self = [&](int k) {
    Cut c;
    c.size = 1;
    c.leaf[0] = k;
    c.table = cpu::kMasks[0];
    c.signature = Table{1} << (k & 63);
    return c;
  };
  std::uint64_t merges = 0, rated = 0;
  for (NodeId k = net.first_and(); k < nodes; ++k) {
    const std::array<Lit, 2> in{net.fanin0[k], net.fanin1[k]};
    std::array<std::vector<Cut>, 2> below;
    for (int side = 0; side < 2; ++side) {
      const int x = node(in[side]);
      if (net.is_and(static_cast<NodeId>(x))) below[side] = cuts_[x];
      below[side].push_back(self(x));
      if (in[side] & 1)
        for (Cut& c : below[side]) c.table = ~c.table;
    }
    found_.clear();
    for (const Cut& x : below[0])
      for (const Cut& y : below[1]) {
        ++merges;
        Cut c;
        if (!merge(x, y, leaves, c)) continue;
        const auto same = [&](const Cut& d) {
          return d.signature == c.signature && d.size == c.size &&
                 std::equal(c.leaf.begin(), c.leaf.begin() + c.size, d.leaf.begin());
        };
        if (std::any_of(found_.begin(), found_.end(), same)) continue;
        rate(c);
        ++rated;
        c.area *= 1 + 0.2 * (static_cast<double>(rng() >> 11) * 0x1p-53);
        found_.push_back(c);
      }
    const auto keep = std::min(found_.size(), static_cast<std::size_t>(limit));
    std::partial_sort(found_.begin(), found_.begin() + static_cast<std::ptrdiff_t>(keep),
                      found_.end(), [](const Cut& x, const Cut& y) {
                        return x.arrival != y.arrival ? x.arrival < y.arrival : x.area < y.area;
                      });
    cuts_[k].assign(found_.begin(), found_.begin() + static_cast<std::ptrdiff_t>(keep));
    arrival_[k] = cuts_[k][0].arrival;
    flow_[k] = cuts_[k][0].area / std::max(1, users_[k]);
  }
  work += 50 * merges + 500 * rated;

  // From the outputs down: the smallest cut that is early enough.
  int latest = depth;
  for (Lit x : net.pos) latest = std::max(latest, arrival_[node(x)]);
  required_.assign(nodes, INT_MAX);
  for (Lit x : net.pos) required_[node(x)] = latest;
  std::vector<const Cut*> chosen(nodes, nullptr);
  for (NodeId k = net.num_nodes(); k-- > net.first_and();) {
    if (required_[k] == INT_MAX) continue;
    const Cut* best = nullptr;
    for (const Cut& c : cuts_[k])
      if (c.arrival <= required_[k] && (!best || c.area < best->area)) best = &c;
    chosen[k] = best;
    const int slack = required_[k] - best->arrival;
    for (int i = 0; i < best->size; ++i)
      required_[best->leaf[i]] =
          std::min(required_[best->leaf[i]], arrival_[best->leaf[i]] + slack);
  }

  Aig result = Aig::with_inputs(net.num_pis);
  std::vector<int> level(result.num_nodes(), 0);
  std::vector<Lit> map(nodes);
  for (NodeId i = 0; i < net.first_and(); ++i) map[i] = make_lit(i);
  const auto tree = [&](std::vector<Lit>& lits) -> Lit {
    if (lits.empty()) return 1;
    const auto later = [&](Lit x, Lit y) { return level[lit_id(x)] > level[lit_id(y)]; };
    std::make_heap(lits.begin(), lits.end(), later);
    while (lits.size() > 1) {
      std::pop_heap(lits.begin(), lits.end(), later);
      const Lit x = lits.back();
      lits.pop_back();
      std::pop_heap(lits.begin(), lits.end(), later);
      const Lit y = lits.back();
      const int above = std::max(level[lit_id(x)], level[lit_id(y)]) + 1;
      lits.back() = result.add_and(std::min(x, y), std::max(x, y));
      level.push_back(above);
      std::push_heap(lits.begin(), lits.end(), later);
    }
    return lits[0];
  };
  std::vector<Lit> factors, products;
  for (NodeId k = net.first_and(); k < nodes; ++k) {
    if (!chosen[k]) continue;
    const Cut& c = *chosen[k];
    products.clear();
    for (const Cube& q : form(c.table).cubes[c.phase]) {
      factors.clear();
      for (unsigned left = q.pos | q.neg; left; left &= left - 1) {
        const int i = std::countr_zero(left);
        factors.push_back(map[c.leaf[i]] ^ (q.neg >> i & 1));
      }
      products.push_back(tree(factors) ^ 1);
    }
    map[k] = tree(products) ^ 1 ^ static_cast<Lit>(c.phase);
  }
  for (Lit x : net.pos) result.add_po(map[lit_id(x)] ^ (x & 1));
  work += 30 * nodes;
  return result;
}

}  // namespace aig::search
