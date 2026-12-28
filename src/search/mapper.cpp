#include "search/mapper.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <utility>

#include "sop.hpp"

namespace aig::search {
namespace {

// Exchanges variables x < y of a table.
std::uint64_t exchange(std::uint64_t t, int x, int y) {
  const int shift = (1 << y) - (1 << x);
  const std::uint64_t high = kMasks[x] & ~kMasks[y];  // x is 1 and y is 0
  const std::uint64_t moved = (t ^ t >> shift) & high;
  return t ^ moved ^ moved << shift;
}

int index(Lit x) { return static_cast<int>(lit_id(x)); }

// A balanced tree over signals of levels t has ceil(log2(sum of 2^t)) levels.
int levels(std::uint64_t sum) { return sum <= 1 ? 0 : std::bit_width(sum - 1); }

}  // namespace

std::uint32_t Mapper::form(Table table) {
  if (2 * forms_.size() >= keys_.size()) {
    const std::size_t size = std::max<std::size_t>(1 << 12, 2 * keys_.size());
    std::vector<Table> keys(size);
    std::vector<std::uint32_t> values(size, 0);
    for (std::size_t i = 0; i < keys_.size(); ++i) {
      if (!values_[i]) continue;
      std::size_t at = keys_[i] * 0x9e3779b97f4a7c15ull >> 32 & (size - 1);
      while (values[at]) at = (at + 1) & (size - 1);
      keys[at] = keys_[i];
      values[at] = values_[i];
    }
    keys_ = std::move(keys);
    values_ = std::move(values);
  }
  const std::size_t mask = keys_.size() - 1;
  std::size_t at = table * 0x9e3779b97f4a7c15ull >> 32 & mask;
  while (values_[at] && keys_[at] != table) at = (at + 1) & mask;
  if (values_[at]) return values_[at] - 1;
  Form f;
  struct Wide {
    unsigned pos, neg;
  };
  std::vector<Wide> cubes;
  for (int phase = 0; phase < 2; ++phase) {
    const Table t = phase ? ~table : table;
    cubes.clear();
    cover(t, t, kLeaves, cubes, 64);
    int gates = std::max(0, static_cast<int>(cubes.size()) - 1);
    f.first[phase] = static_cast<std::uint32_t>(cubes_.size());
    f.count[phase] = static_cast<std::uint8_t>(cubes.size());
    for (const Wide& q : cubes) {
      gates += std::max(0, std::popcount(q.pos | q.neg) - 1);
      cubes_.push_back({static_cast<std::uint8_t>(q.pos), static_cast<std::uint8_t>(q.neg)});
    }
    f.gates[phase] = static_cast<std::uint8_t>(std::min(gates, 255));
  }
  forms_.push_back(f);
  keys_[at] = table;
  values_[at] = static_cast<std::uint32_t>(forms_.size());
  return static_cast<std::uint32_t>(forms_.size() - 1);
}

// Joins the leaves of two cuts and expresses both tables over them.
bool Mapper::merge(const Cut& x, const Cut& y, int leaves, Cut& to) const {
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
  to.size = static_cast<std::uint8_t>(n);
  to.signature = x.signature | y.signature;
  const auto spread = [](Table t, const std::array<int, kLeaves>& at, int size) {
    for (int v = size; v-- > 0;)
      if (at[v] != v) t = exchange(t, v, at[v]);
    return t;
  };
  to.table = spread(x.table, at_x, x.size) & spread(y.table, at_y, y.size);
  return true;
}

int Mapper::phase_arrival(const Cut& cut, const Form& f, int phase) const {
  // Levels relative to a base, so that their powers of two fit; much earlier signals round up.
  int last = 0;
  for (int i = 0; i < cut.size; ++i) last = std::max(last, arrival_[cut.leaf[i]]);
  const int base = std::max(0, last - 40);
  std::array<std::uint64_t, kLeaves> weight{};
  for (int i = 0; i < cut.size; ++i)
    weight[i] = std::uint64_t{1} << std::max(0, arrival_[cut.leaf[i]] - base);
  std::uint64_t sum = 0;
  const Cube* q = &cubes_[f.first[phase]];
  for (int c = 0; c < f.count[phase]; ++c) {
    std::uint64_t product = 0;
    for (unsigned left = q[c].pos | q[c].neg; left; left &= left - 1)
      product += weight[std::countr_zero(left)];
    sum += std::uint64_t{1} << levels(product);
  }
  return base + levels(sum);
}

void Mapper::rate(Cut& cut, int required) const {
  const Form& f = forms_[cut.form];
  const std::array<int, 2> at{phase_arrival(cut, f, 0), phase_arrival(cut, f, 1)};
  int phase = at[1] < at[0] || (at[1] == at[0] && f.gates[1] < f.gates[0]);
  if (at[phase ^ 1] <= required && f.gates[phase ^ 1] < f.gates[phase]) phase ^= 1;
  cut.phase = static_cast<std::uint8_t>(phase);
  cut.arrival = static_cast<std::int16_t>(at[phase]);
}

double Mapper::flow(const Cut& cut) const {
  double sum = forms_[cut.form].gates[cut.phase];
  for (int i = 0; i < cut.size; ++i) sum += flow_[cut.leaf[i]];
  return sum;
}

int Mapper::hold(const Cut& cut) {
  int gates = 0;
  stack_.clear();
  const auto take = [&](const Cut& c) {
    gates += forms_[c.form].gates[c.phase];
    for (int i = 0; i < c.size; ++i)
      if (refs_[c.leaf[i]]++ == 0) stack_.push_back(c.leaf[i]);
  };
  take(cut);
  while (!stack_.empty()) {
    const int k = stack_.back();
    stack_.pop_back();
    if (best_[k].size) take(best_[k]);
  }
  return gates;
}

int Mapper::drop(const Cut& cut) {
  int gates = 0;
  stack_.clear();
  const auto leave = [&](const Cut& c) {
    gates += forms_[c.form].gates[c.phase];
    for (int i = 0; i < c.size; ++i)
      if (--refs_[c.leaf[i]] == 0) stack_.push_back(c.leaf[i]);
  };
  leave(cut);
  while (!stack_.empty()) {
    const int k = stack_.back();
    stack_.pop_back();
    if (best_[k].size) leave(best_[k]);
  }
  return gates;
}

// Kind 0 chooses by arrival, 1 by flow, 2 by the gates added.
void Mapper::pass(const Aig& net, const Options& options, int kind, std::mt19937_64& rng,
                  std::uint64_t& work) {
  const auto limit = static_cast<std::size_t>(options.cuts);
  const int leaves = std::clamp(options.leaves, 2, kLeaves);
  std::uint64_t merges = 0, rated = 0, walked = 0;
  std::vector<Cut> side[2];
  for (NodeId node = net.first_and(); node < net.num_nodes(); ++node) {
    const auto k = static_cast<std::size_t>(node);
    const bool used = kind > 0 && refs_[k] > 0;
    const int required = kind == 0 ? -1 : required_[k];
    if (kind == 2 && used) walked += static_cast<std::uint64_t>(drop(best_[k]));
    const std::array<Lit, 2> in{net.fanin0[k], net.fanin1[k]};
    for (int s = 0; s < 2; ++s) {
      const auto x = static_cast<std::size_t>(index(in[s]));
      side[s].assign(cuts_.begin() + static_cast<std::ptrdiff_t>(x * stride_),
                     cuts_.begin() + static_cast<std::ptrdiff_t>(x * stride_ + kept_[x]));
      if (in[s] & 1)
        for (Cut& c : side[s]) c.table = ~c.table;
    }
    found_.clear();
    const auto better = [&](const Cut& x, const Cut& y) {
      if (kind == 0) {
        if (x.arrival != y.arrival) return x.arrival < y.arrival;
        if (x.size != y.size) return x.size < y.size;
        return x.area < y.area;
      }
      const bool late_x = x.arrival > required, late_y = y.arrival > required;
      if (late_x != late_y) return late_y;
      if (late_x && x.arrival != y.arrival) return x.arrival < y.arrival;
      if (x.area != y.area) return x.area < y.area;
      return x.arrival != y.arrival ? x.arrival < y.arrival : x.size < y.size;
    };
    const auto price = [&](Cut& c) {
      rate(c, required);
      double area;
      if (kind == 2) {
        area = hold(c);
        walked += static_cast<std::uint64_t>(area);
        drop(c);
      } else {
        area = flow(c);
      }
      if (options.noise > 0)
        area *= 1 + options.noise * (static_cast<double>(rng() >> 11) * 0x1p-53);
      c.area = static_cast<float>(area);
      ++rated;
    };
    if (kind > 0) {  // the last choice stays possible, whatever became of the cuts below
      Cut c = best_[k];
      price(c);
      found_.push_back(c);
    }
    for (const Cut& x : side[0])
      for (const Cut& y : side[1]) {
        ++merges;
        Cut c;
        if (!merge(x, y, leaves, c)) continue;
        // Skip a cut that contains another one, and drop those that contain this one.
        const auto inside = [](const Cut& p, const Cut& q) {
          return p.size <= q.size && !(p.signature & ~q.signature) &&
                 std::includes(q.leaf.begin(), q.leaf.begin() + q.size, p.leaf.begin(),
                               p.leaf.begin() + p.size);
        };
        if (std::any_of(found_.begin(), found_.end(), [&](const Cut& d) { return inside(d, c); }))
          continue;
        std::erase_if(found_, [&](const Cut& d) { return inside(c, d); });
        c.form = form(c.table);
        price(c);
        if (found_.size() < limit) {
          found_.push_back(c);
        } else {
          const auto worst = std::max_element(found_.begin(), found_.end(), better);
          if (better(c, *worst)) *worst = c;
        }
      }
    std::sort(found_.begin(), found_.end(), better);
    best_[k] = found_[0];
    arrival_[k] = best_[k].arrival;
    flow_[k] = static_cast<float>(flow(best_[k]) / std::max(1.0f, users_[k]));
    if (kind == 2 && used) hold(best_[k]);
    Cut* to = &cuts_[k * stride_];
    std::copy(found_.begin(), found_.end(), to);
    // The gate itself is a leaf of cuts above.
    Cut self;
    self.size = 1;
    self.leaf[0] = static_cast<int>(k);
    self.table = kMasks[0];
    self.signature = Table{1} << (k & 63);
    to[found_.size()] = self;
    kept_[k] = static_cast<std::uint8_t>(found_.size() + 1);
  }
  work += 15 * merges + 40 * rated + 5 * walked;
}

// Levels from each leaf of a cut to its root, in the tree that is best for the arrivals.
std::array<int, 6> Mapper::spans(const Cut& cut) const {
  struct Part {
    int level;
    std::array<std::int8_t, kLeaves> span;  // -1 for leaves that are not in this part
  };
  const Form& f = forms_[cut.form];
  const auto join = [](std::vector<Part>& parts) {
    const auto later = [](const Part& p, const Part& q) { return p.level > q.level; };
    std::sort(parts.begin(), parts.end(), later);
    while (parts.size() > 1) {
      Part y = parts.back();
      parts.pop_back();
      const Part x = parts.back();
      parts.pop_back();
      y.level = 1 + std::max(x.level, y.level);
      for (std::size_t i = 0; i < kLeaves; ++i) {
        const int span = std::max(x.span[i], y.span[i]);
        y.span[i] = static_cast<std::int8_t>(span < 0 ? -1 : span + 1);
      }
      parts.insert(std::lower_bound(parts.begin(), parts.end(), y, later), y);
    }
  };
  std::vector<Part> products, factors;
  for (int j = 0; j < f.count[cut.phase]; ++j) {
    const Cube q = cubes_[f.first[cut.phase] + static_cast<std::size_t>(j)];
    factors.clear();
    for (unsigned left = q.pos | q.neg; left; left &= left - 1) {
      const auto i = static_cast<std::size_t>(std::countr_zero(left));
      Part one{arrival_[cut.leaf[i]], {}};
      one.span.fill(-1);
      one.span[i] = 0;
      factors.push_back(one);
    }
    join(factors);
    if (!factors.empty()) products.push_back(factors[0]);
  }
  join(products);
  std::array<int, kLeaves> result{};
  if (!products.empty())
    for (std::size_t i = 0; i < kLeaves; ++i) result[i] = std::max<int>(0, products[0].span[i]);
  return result;
}

// Latest arrivals for the current choice, and how often each gate is used in it.
void Mapper::require(const Aig& net, int depth) {
  for (Lit x : net.pos) depth = std::max(depth, arrival_[index(x)]);
  std::fill(required_.begin(), required_.end(), SHRT_MAX);
  std::fill(refs_.begin(), refs_.end(), 0);
  for (Lit x : net.pos) {
    required_[index(x)] = depth;
    ++refs_[index(x)];
  }
  for (NodeId k = net.num_nodes(); k-- > net.first_and();) {
    if (!refs_[k]) continue;
    const Cut& c = best_[k];
    const auto span = spans(c);
    for (int i = 0; i < c.size; ++i) {
      ++refs_[c.leaf[i]];
      int& need = required_[c.leaf[i]];
      need = std::min(need, required_[k] - span[static_cast<std::size_t>(i)]);
    }
  }
}

Aig Mapper::build(const Aig& net) const {
  const std::size_t nodes = net.num_nodes();
  Aig result = Aig::with_inputs(net.num_pis);
  std::vector<int> level(result.num_nodes(), 0);
  std::vector<Lit> map(nodes, 0);
  for (NodeId i = 0; i < net.first_and(); ++i) map[i] = make_lit(i);
  std::size_t size = 1 << 12;
  while (size < 4 * nodes) size *= 2;
  std::vector<NodeId> table(size, 0);  // gates by operands
  const auto conjunction = [&](Lit x, Lit y) -> Lit {
    if (x > y) std::swap(x, y);
    if (x == 0 || x == (y ^ 1)) return 0;
    if (x == 1 || x == y) return y;
    if (4 * static_cast<std::size_t>(result.num_ands()) >= 3 * table.size()) {
      std::vector<NodeId> old(2 * table.size(), 0);
      std::swap(old, table);
      for (NodeId g : old) {
        if (!g) continue;
        std::size_t at = ((std::uint64_t{result.fanin0[g]} << 32 | result.fanin1[g]) *
                          0x9e3779b97f4a7c15ull >> 32) & (table.size() - 1);
        while (table[at]) at = (at + 1) & (table.size() - 1);
        table[at] = g;
      }
    }
    std::size_t at =
        ((std::uint64_t{x} << 32 | y) * 0x9e3779b97f4a7c15ull >> 32) & (table.size() - 1);
    for (; table[at]; at = (at + 1) & (table.size() - 1))
      if (result.fanin0[table[at]] == x && result.fanin1[table[at]] == y)
        return make_lit(table[at]);
    const Lit made = result.add_and(x, y);
    table[at] = lit_id(made);
    level.push_back(1 + std::max(level[lit_id(x)], level[lit_id(y)]));
    return made;
  };
  // Joins the earliest two first; equal levels in the order of their literals, to share more.
  const auto tree = [&](std::vector<Lit>& lits) -> Lit {
    if (lits.empty()) return 1;
    const auto later = [&](Lit x, Lit y) {
      const int p = level[lit_id(x)], q = level[lit_id(y)];
      return p != q ? p > q : x > y;
    };
    std::sort(lits.begin(), lits.end(), later);
    while (lits.size() > 1) {
      const Lit x = lits.back();
      lits.pop_back();
      const Lit y = lits.back();
      lits.pop_back();
      const Lit made = conjunction(x, y);
      lits.insert(std::lower_bound(lits.begin(), lits.end(), made, later), made);
    }
    return lits[0];
  };
  std::vector<Lit> factors, products;
  for (NodeId k = net.first_and(); k < nodes; ++k) {
    if (!refs_[k]) continue;
    const Cut& c = best_[k];
    const Form& f = forms_[c.form];
    products.clear();
    for (int j = 0; j < f.count[c.phase]; ++j) {
      const Cube q = cubes_[f.first[c.phase] + static_cast<std::size_t>(j)];
      factors.clear();
      for (unsigned left = q.pos | q.neg; left; left &= left - 1) {
        const int i = std::countr_zero(left);
        factors.push_back(map[c.leaf[i]] ^ (static_cast<unsigned>(q.neg) >> i & 1));
      }
      products.push_back(tree(factors) ^ 1);
    }
    map[k] = tree(products) ^ 1 ^ c.phase;
  }
  for (Lit x : net.pos) result.add_po(map[lit_id(x)] ^ (x & 1));
  return result;
}

Aig Mapper::run(const Aig& net, int depth, const Options& options, std::mt19937_64& rng,
                std::uint64_t& work) {
  const std::size_t nodes = net.num_nodes();
  if (forms_.size() > (1u << 20)) {
    forms_.clear();
    cubes_.clear();
    keys_.clear();
    values_.clear();
  }
  stride_ = static_cast<std::size_t>(options.cuts) + 2;
  cuts_.resize(nodes * stride_);
  kept_.assign(nodes, 0);
  best_.assign(nodes, Cut{});
  arrival_.assign(nodes, 0);
  required_.assign(nodes, 0);
  refs_.assign(nodes, 0);
  flow_.assign(nodes, 0);
  users_.assign(nodes, 0);
  for (NodeId k = net.first_and(); k < nodes; ++k)
    for (Lit x : {net.fanin0[k], net.fanin1[k]}) ++users_[index(x)];
  for (Lit x : net.pos) ++users_[index(x)];
  for (std::size_t k = 1; k < net.first_and(); ++k) {
    Cut& c = cuts_[k * stride_];
    c = Cut{};
    c.size = 1;
    c.leaf[0] = static_cast<int>(k);
    c.table = kMasks[0];
    c.signature = Table{1} << (k & 63);
    kept_[k] = 1;
  }
  kept_[0] = 1;  // the constant is a cut without leaves
  cuts_[0] = Cut{};
  pass(net, options, 0, rng, work);
  require(net, depth);
  for (int i = 0; i < options.flow_passes + options.exact_passes; ++i) {
    // Users in the choice count more than those in the old circuit.
    for (std::size_t k = 0; k < nodes; ++k)
      users_[k] = (users_[k] + 2 * static_cast<float>(refs_[k])) / 3;
    pass(net, options, i < options.flow_passes ? 1 : 2, rng, work);
    require(net, depth);
  }
  work += 100 * nodes;
  return build(net);
}

}  // namespace aig::search
