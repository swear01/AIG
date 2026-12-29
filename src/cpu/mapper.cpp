#include "cpu/mapper.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <span>
#include <utility>

#include "cpu/sop.hpp"
#include "cpu/team.hpp"

namespace aig::cpu {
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
  if (values_[at]) {
    Form& known = forms_[values_[at] - 1];
    if (trees_ && !known.split) decompose(table, known);
    return values_[at] - 1;
  }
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
  if (trees_) decompose(table, f);
  forms_.push_back(f);
  keys_[at] = table;
  values_[at] = static_cast<std::uint32_t>(forms_.size());
  return static_cast<std::uint32_t>(forms_.size() - 1);
}

// Splits off blocks that share no variables with the rest of the function, as long as there are
// any: conjunctions and parities of two signals, then any functions of three. What is left becomes
// a sum of products over the blocks.
void Mapper::decompose(Table t, Form& f) {
  f.split = true;
  if (std::min(f.count[0], f.count[1]) <= 1) return;
  struct Draft {
    std::vector<std::uint8_t> literals;
    bool parity = false;
  };
  std::vector<Draft> steps;
  std::array<std::uint8_t, kLeaves> lit{};  // the signal that each variable stands for
  for (std::size_t v = 0; v < kLeaves; ++v) lit[v] = static_cast<std::uint8_t>(2 * v);
  const auto cofactor = [](Table x, int v, bool one) {
    const int shift = 1 << v;
    return one ? (x & kMasks[v]) | (x & kMasks[v]) >> shift
               : (x & ~kMasks[v]) | (x & ~kMasks[v]) << shift;
  };
  // `once` marks the literals whose signals nothing else uses.
  const auto add = [&](std::vector<std::uint8_t> literals, bool parity, unsigned once) {
    Draft d;
    d.parity = parity;
    bool inverted = false;
    for (std::size_t i = 0; i < literals.size(); ++i) {
      std::uint8_t x = literals[i];
      // Take over the operands of a step of the same kind.
      const bool open = once >> i & 1 && x >= 2 * kLeaves && (parity || !(x & 1)) &&
                        steps[static_cast<std::size_t>(x / 2 - kLeaves)].parity == parity;
      if (parity) {
        inverted ^= x & 1;
        x &= 0xfe;
      }
      if (open) {
        auto& from = steps[static_cast<std::size_t>(x / 2 - kLeaves)].literals;
        d.literals.insert(d.literals.end(), from.begin(), from.end());
        from.clear();
      } else {
        d.literals.push_back(x);
      }
    }
    steps.push_back(std::move(d));
    return static_cast<std::uint8_t>(2 * (kLeaves + static_cast<int>(steps.size()) - 1) + inverted);
  };
  // Sum of products of a function of the current variables, or of its complement.
  const auto sum = [&](Table x) {
    struct Wide {
      unsigned pos, neg;
    };
    std::array<std::vector<Wide>, 2> cubes;
    std::array<int, 2> cost{};
    for (std::size_t phase = 0; phase < 2; ++phase) {
      const Table on = phase ? ~x : x;
      cover(on, on, kLeaves, cubes[phase], 64);
      for (const Wide& q : cubes[phase]) cost[phase] += std::popcount(q.pos | q.neg);
    }
    const std::size_t phase = cost[1] < cost[0];
    std::array<int, kLeaves> uses{};
    for (const Wide& q : cubes[phase])
      for (unsigned left = q.pos | q.neg; left; left &= left - 1)
        ++uses[static_cast<std::size_t>(std::countr_zero(left))];
    std::vector<std::uint8_t> products;
    for (const Wide& q : cubes[phase]) {
      std::vector<std::uint8_t> factors;
      unsigned once = 0;
      for (unsigned left = q.pos | q.neg; left; left &= left - 1) {
        const int v = std::countr_zero(left);
        once |= unsigned{uses[static_cast<std::size_t>(v)] == 1} << factors.size();
        factors.push_back(
            static_cast<std::uint8_t>(lit[static_cast<std::size_t>(v)] ^ (q.neg >> v & 1)));
      }
      const std::uint8_t product = factors.size() == 1 ? factors[0] : add(factors, false, once);
      products.push_back(static_cast<std::uint8_t>(product ^ 1));
    }
    const std::uint8_t made = products.size() == 1 ? products[0] : add(products, false, ~0u);
    return static_cast<std::uint8_t>(made ^ 1 ^ phase);
  };
  const auto find = [&]() -> bool {
    std::array<int, kLeaves> v{};
    int n = 0;
    for (int i = 0; i < kLeaves; ++i)
      if (cofactor(t, i, false) != cofactor(t, i, true)) v[static_cast<std::size_t>(n++)] = i;
    const auto at = [&](int i) { return static_cast<std::size_t>(v[static_cast<std::size_t>(i)]); };
    const auto replace = [&](std::size_t x, std::uint8_t by, Table low, Table high) {
      lit[x] = by;
      t = (low & ~kMasks[x]) | (high & kMasks[x]);
    };
    for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j) {
        const std::size_t x = at(i), y = at(j);
        std::array<Table, 4> c;
        for (std::size_t k = 0; k < 4; ++k)
          c[k] = cofactor(cofactor(t, static_cast<int>(x), k & 1), static_cast<int>(y), k >> 1);
        if (c[0] == c[3] && c[1] == c[2]) {
          replace(x, add({lit[x], lit[y]}, true, 3), c[0], c[1]);
          return true;
        }
        for (std::size_t k = 0; k < 4; ++k) {
          if (c[k ^ 1] != c[k ^ 2] || c[k ^ 1] != c[k ^ 3]) continue;
          const auto a = static_cast<std::uint8_t>(lit[x] ^ !(k & 1));
          const auto b = static_cast<std::uint8_t>(lit[y] ^ !(k >> 1));
          replace(x, add({a, b}, false, 3), c[k ^ 1], c[k]);
          return true;
        }
      }
    if (n < 4) return false;
    for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j)
        for (int l = j + 1; l < n; ++l) {
          const std::array<std::size_t, 3> x{at(i), at(j), at(l)};
          std::array<Table, 8> c;
          Table block = 0, other = 0;
          bool two = true;
          for (std::size_t k = 0; k < 8 && two; ++k) {
            c[k] = t;
            Table here = ~Table{0};
            for (std::size_t b = 0; b < 3; ++b) {
              c[k] = cofactor(c[k], static_cast<int>(x[b]), k >> b & 1);
              here &= k >> b & 1 ? kMasks[x[b]] : ~kMasks[x[b]];
            }
            if (c[k] == c[0]) continue;
            if (!block) other = c[k];
            two = c[k] == other;
            block |= here;
          }
          if (!two) continue;
          replace(x[0], sum(block), c[0], other);
          return true;
        }
    return false;
  };
  bool split = false;
  while (find()) split = true;
  if (!split) return;
  f.root = sum(t);
  int gates = 0;
  f.steps = static_cast<std::uint32_t>(steps_.size());
  f.step_count = static_cast<std::uint8_t>(steps.size());
  for (const Draft& d : steps) {
    const int n = static_cast<int>(d.literals.size());
    gates += std::max(0, n - 1) * (d.parity ? 3 : 1);
    steps_.push_back({static_cast<std::uint32_t>(literals_.size()), static_cast<std::uint8_t>(n),
                      d.parity});
    literals_.insert(literals_.end(), d.literals.begin(), d.literals.end());
  }
  f.gates[2] = static_cast<std::uint8_t>(std::min(gates, 254));
}

// Joins the leaves of two cuts and notes the place of each leaf of x and y.
inline bool Mapper::join(const Cut& x, const Cut& y, int leaves, Cut& to, Places& at) {
  int n = 0, i = 0, j = 0;
  while (i < x.size || j < y.size) {
    if (n == leaves) return false;
    const int a = i < x.size ? x.leaf[i] : INT_MAX, b = j < y.size ? y.leaf[j] : INT_MAX;
    to.leaf[n] = std::min(a, b);
    at[0][i] = at[1][j] = static_cast<std::uint8_t>(n);
    i += a <= b;
    j += b <= a;
    ++n;
  }
  to.size = static_cast<std::uint8_t>(n);
  to.signature = x.signature | y.signature;
  return true;
}

// Conjunction of both tables over the joined leaves; `inverted` has bit 0 for x and bit 1 for y.
inline Mapper::Table Mapper::conjunction(const Cut& x, const Cut& y, unsigned inverted,
                                         const Places& at) {
  const auto spread = [](Table t, const auto& to, int size) {
    for (int v = size; v-- > 0;)
      if (to[v] != v) t = exchange(t, v, to[v]);
    return t;
  };
  return (spread(x.table, at[0], x.size) ^ (Table{0} - (inverted & 1))) &
         (spread(y.table, at[1], y.size) ^ (Table{0} - (inverted >> 1)));
}

int Mapper::phase_arrival(const Cut& cut, const Form& f, int phase) const {
  return cover_arrival(weigh(cut), f, phase);
}

// Levels relative to a base, so that their powers of two fit; much earlier signals round up.
Mapper::Weights Mapper::weigh(const Cut& cut) const {
  int last = 0;
  for (int i = 0; i < cut.size; ++i) last = std::max(last, arrival_[cut.leaf[i]]);
  Weights w;
  w.base = std::max(0, last - 40);
  std::array<std::uint64_t, kLeaves> weight{};
  for (int i = 0; i < cut.size; ++i)
    weight[i] = std::uint64_t{1} << std::max(0, arrival_[cut.leaf[i]] - w.base);
  for (std::size_t half = 0; half < 2; ++half) {
    const std::uint64_t* x = &weight[3 * half];
    w.sums[half] = {0, x[0], x[1], x[0] + x[1], x[2], x[0] + x[2], x[1] + x[2], x[0] + x[1] + x[2]};
  }
  return w;
}

int Mapper::cover_arrival(const Weights& w, const Form& f, int phase) const {
  std::uint64_t sum = 0;
  const Cube* q = cubes_.data() + f.first[phase];
  for (int c = 0; c < f.count[phase]; ++c) {
    const unsigned used = q[c].pos | q[c].neg;
    sum += std::uint64_t{1} << levels(w.sums[0][used & 7] + w.sums[1][used >> 3]);
  }
  return w.base + levels(sum);
}

int Mapper::tree_arrival(const Cut& cut, const Form& f) const {
  std::array<int, 6 + 256> level;
  for (int i = 0; i < cut.size; ++i) level[static_cast<std::size_t>(i)] = arrival_[cut.leaf[i]];
  std::array<int, 64> open;
  for (std::size_t j = 0; j < f.step_count; ++j) {
    const Step& step = steps_[f.steps + j];
    std::size_t n = step.count;
    for (std::size_t i = 0; i < n; ++i) {  // latest first
      const int x = level[literals_[step.first + i] >> 1];
      std::size_t to = i;
      for (; to > 0 && open[to - 1] < x; --to) open[to] = open[to - 1];
      open[to] = x;
    }
    for (; n > 1; --n) {
      const int x = open[n - 2] + (step.parity ? 2 : 1);
      std::size_t to = n - 2;
      for (; to > 0 && open[to - 1] < x; --to) open[to] = open[to - 1];
      open[to] = x;
    }
    level[kLeaves + j] = step.count ? open[0] : 0;
  }
  return level[f.root >> 1];
}

void Mapper::rate(Cut& cut, int required, const Mapper& cache) const {
  const Form& f = cache.forms_[cut.form];
  // A smaller cover that is early enough needs no comparison.
  int phase = f.gates[1] < f.gates[0];
  std::array<int, 2> at;
  const Weights w = weigh(cut);
  at[phase] = cache.cover_arrival(w, f, phase);
  if (at[phase] > required || f.gates[0] == f.gates[1]) {
    at[phase ^ 1] = cache.cover_arrival(w, f, phase ^ 1);
    if (at[phase ^ 1] < at[phase]) phase ^= 1;
  }
  int arrival = at[phase];
  if (trees_ && f.gates[2] != 255) {
    const int tree = tree_arrival(cut, f);
    const bool smaller = f.gates[2] < f.gates[phase];
    if (arrival <= required ? tree <= required && smaller
                            : tree < arrival || (tree == arrival && smaller)) {
      phase = 2;
      arrival = tree;
    }
  }
  cut.phase = static_cast<std::uint8_t>(phase);
  cut.arrival = static_cast<std::int16_t>(arrival);
}

double Mapper::flow(const Cut& cut, const Mapper& cache) const {
  double sum = cache.forms_[cut.form].gates[cut.phase];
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

// Workers share the graph and earlier levels, but not mutable form
// interning tables or candidate scratch. The winning forms are interned
// into the owning Mapper before required times or exact recovery use them.
struct Mapper::Batch {
  std::vector<std::vector<NodeId>> levels;
  std::vector<Mapper> caches;
  Parallel* plan = nullptr;

  void prepare(const Aig& net, const Options& options, Parallel* request) {
    if (!request) return;
    request->used = false;
    if (request->team.size() < 2 || !request->chunk || options.trees || options.noise != 0 ||
        net.num_ands() < request->min_work) return;
    std::vector<unsigned> level(net.num_nodes());
    unsigned deepest = 0;
    for (auto k = net.first_and(); k < net.num_nodes(); ++k) {
      level[k] = 1 + std::max(level[index(net.fanin0[k])], level[index(net.fanin1[k])]);
      deepest = std::max(deepest, level[k]);
    }
    if (!deepest || net.num_ands() / deepest < request->min_width) return;
    levels.resize(deepest + 1);
    for (auto k = net.first_and(); k < net.num_nodes(); ++k) levels[level[k]].push_back(k);
    // Only count roots on levels that can keep the whole team busy.
    uint64_t eligible = 0;
    for (auto& row : levels)
      if (row.size() >= request->chunk * request->team.size()) eligible += row.size();
    if (eligible * options.leaves * options.cuts < 48ULL * request->min_work) return;
    plan = request;
    caches.resize(plan->team.size());
  }
};

// Kind 0 chooses by arrival, 1 by flow, 2 by the gates added.
void Mapper::pass(const Aig& net, const Options& options, int kind, std::mt19937_64& rng,
                  std::uint64_t& work, Batch* batch) {
  const auto limit = static_cast<std::size_t>(options.cuts);
  const int leaves = std::clamp(options.leaves, 2, kLeaves);
  auto one = [&](NodeId node, Mapper& cache) {
    auto& found = cache.found_;
    std::uint64_t merges = 0, rated = 0, walked = 0;
    const auto k = static_cast<std::size_t>(node);
    const bool used = kind > 0 && refs_[k] > 0;
    const int required = kind == 0 ? -1 : required_[k];
    if (kind == 2 && used) walked += static_cast<std::uint64_t>(drop(best_[k]));
    const std::array<Lit, 2> in{net.fanin0[k], net.fanin1[k]};
    const auto x0 = static_cast<std::size_t>(index(in[0])),
               y0 = static_cast<std::size_t>(index(in[1]));
    const std::span<const Cut> side0(&cuts_[x0 * stride_], kept_[x0]),
        side1(&cuts_[y0 * stride_], kept_[y0]);
    const unsigned inverted = (in[0] & 1) | (in[1] & 1) << 1;
    found.clear();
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
      rate(c, required, cache);
      double area;
      if (kind == 2) {
        area = hold(c);
        walked += static_cast<std::uint64_t>(area);
        drop(c);
      } else {
        area = flow(c, cache);
      }
      if (options.noise > 0)
        area *= 1 + options.noise * (static_cast<double>(rng() >> 11) * 0x1p-53);
      c.area = static_cast<float>(area);
      ++rated;
    };
    if (kind > 0) {  // the last choice stays possible, whatever became of the cuts below
      Cut c = best_[k];
      if (&cache != this) c.form = cache.form(c.table);
      price(c);
      found.push_back(c);
    }
    merges += side0.size() * side1.size();
    for (const Cut& x : side0)
      for (const Cut& y : side1) {
        if (std::popcount(x.signature | y.signature) > leaves) continue;
        Cut c;
        Places at;
        if (!join(x, y, leaves, c, at)) continue;
        // Skip a cut that contains another one, and drop those that contain this one.
        const auto inside = [](const Cut& p, const Cut& q) {
          return p.size <= q.size && !(p.signature & ~q.signature) &&
                 std::includes(q.leaf.begin(), q.leaf.begin() + q.size, p.leaf.begin(),
                               p.leaf.begin() + p.size);
        };
        if (std::any_of(found.begin(), found.end(), [&](const Cut& d) { return inside(d, c); }))
          continue;
        std::erase_if(found, [&](const Cut& d) { return inside(c, d); });
        c.table = conjunction(x, y, inverted, at);
        c.form = cache.form(c.table);
        price(c);
        if (found.size() < limit) {
          found.push_back(c);
        } else {
          const auto worst = std::max_element(found.begin(), found.end(), better);
          if (better(c, *worst)) *worst = c;
        }
      }
    std::sort(found.begin(), found.end(), better);
    best_[k] = found[0];
    arrival_[k] = best_[k].arrival;
    flow_[k] = static_cast<float>(flow(best_[k], cache) / std::max(1.0f, users_[k]));
    if (kind == 2 && used) hold(best_[k]);
    Cut* to = &cuts_[k * stride_];
    std::copy(found.begin(), found.end(), to);
    // The gate itself is a leaf of cuts above.
    Cut self;
    self.size = 1;
    self.leaf[0] = static_cast<int>(k);
    self.table = kMasks[0];
    self.signature = Table{1} << (k & 63);
    to[found.size()] = self;
    kept_[k] = static_cast<std::uint8_t>(found.size() + 1);
    return 15 * merges + 40 * rated + 5 * walked;
  };
  if (!batch || !batch->plan || kind == 2) {
    for (NodeId node = net.first_and(); node < net.num_nodes(); ++node) {
      if ((node & 255) == 0) options.stop.check();
      work += one(node, *this);
    }
    return;
  }
  auto& plan = *batch->plan;
  std::vector<uint64_t> cost(plan.team.size());
  for (const auto& row : batch->levels) {
    options.stop.check();
    if (row.size() < plan.chunk * plan.team.size()) {
      for (auto k : row) work += one(k, *this);
      continue;
    }
    std::atomic<size_t> next{0};
    plan.used = true;
    plan.team.indexed([&](unsigned id) {
      uint64_t local = 0;
      for (;;) {
        auto first = next.fetch_add(plan.chunk, std::memory_order_relaxed);
        if (first >= row.size()) break;
        const auto end = std::min(first + plan.chunk, row.size());
        for (auto i = first; i < end; ++i) local += one(row[i], batch->caches[id]);
      }
      cost[id] += local;
    });
  }
  for (auto n : cost) work += n;
  for (auto k = net.first_and(); k < net.num_nodes(); ++k)
    best_[k].form = form(best_[k].table);
}

// Levels from each leaf of a cut to its root, in the tree that is best for the arrivals.
std::array<int, 6> Mapper::spans(const Cut& cut) const {
  struct Part {
    int level;
    std::array<std::int8_t, kLeaves> span;  // -1 for leaves that are not in this part
  };
  const Form& f = forms_[cut.form];
  const auto join = [](std::vector<Part>& parts, int height = 1) {
    const auto later = [](const Part& p, const Part& q) { return p.level > q.level; };
    std::sort(parts.begin(), parts.end(), later);
    while (parts.size() > 1) {
      Part y = parts.back();
      parts.pop_back();
      const Part x = parts.back();
      parts.pop_back();
      y.level = height + std::max(x.level, y.level);
      for (std::size_t i = 0; i < kLeaves; ++i) {
        const int span = std::max(x.span[i], y.span[i]);
        y.span[i] = static_cast<std::int8_t>(span < 0 ? -1 : span + height);
      }
      parts.insert(std::lower_bound(parts.begin(), parts.end(), y, later), y);
    }
  };
  std::vector<Part> products, factors;
  if (cut.phase == 2) {
    std::vector<Part> signals(static_cast<std::size_t>(kLeaves + f.step_count));
    for (std::size_t i = 0; i < static_cast<std::size_t>(cut.size); ++i) {
      signals[i].level = arrival_[cut.leaf[i]];
      signals[i].span.fill(-1);
      signals[i].span[i] = 0;
    }
    for (std::size_t j = 0; j < f.step_count; ++j) {
      const Step& step = steps_[f.steps + j];
      if (!step.count) continue;
      factors.clear();
      for (std::size_t i = 0; i < step.count; ++i)
        factors.push_back(signals[literals_[step.first + i] >> 1]);
      join(factors, step.parity ? 2 : 1);
      signals[kLeaves + j] = factors[0];
    }
    std::array<int, kLeaves> result{};
    for (std::size_t i = 0; i < kLeaves; ++i)
      result[i] = std::max<int>(0, signals[f.root >> 1].span[i]);
    return result;
  }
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
  const auto parity = [&](Lit x, Lit y) -> Lit {
    const Lit inverted = (x ^ y) & 1;
    x &= ~Lit{1};
    y &= ~Lit{1};
    const Lit one = conjunction(x, y ^ 1), two = conjunction(x ^ 1, y);
    return conjunction(one ^ 1, two ^ 1) ^ 1 ^ inverted;
  };
  const auto tree = [&](std::vector<Lit>& lits, bool odd = false) -> Lit {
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
      const Lit made = odd ? parity(x, y) : conjunction(x, y);
      lits.insert(std::lower_bound(lits.begin(), lits.end(), made, later), made);
    }
    return lits[0];
  };
  std::vector<Lit> factors, products, signals;
  for (NodeId k = net.first_and(); k < nodes; ++k) {
    if (!refs_[k]) continue;
    const Cut& c = best_[k];
    const Form& f = forms_[c.form];
    if (c.phase == 2) {
      signals.assign(static_cast<std::size_t>(kLeaves + f.step_count), 0);
      for (std::size_t i = 0; i < c.size; ++i) signals[i] = map[c.leaf[i]];
      for (std::size_t j = 0; j < f.step_count; ++j) {
        const Step& step = steps_[f.steps + j];
        if (!step.count) continue;
        factors.clear();
        for (std::size_t i = 0; i < step.count; ++i) {
          const std::uint8_t x = literals_[step.first + i];
          factors.push_back(signals[x >> 1] ^ (x & 1));
        }
        signals[kLeaves + j] = tree(factors, step.parity);
      }
      map[k] = signals[f.root >> 1] ^ (f.root & 1);
      continue;
    }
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

void Mapper::prepare(const Aig& net, const Options& options) {
  const std::size_t nodes = net.num_nodes();
  if (forms_.size() > (1u << 20)) {
    forms_.clear();
    cubes_.clear();
    steps_.clear();
    literals_.clear();
    keys_.clear();
    values_.clear();
  }
  trees_ = options.trees;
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
}

Aig Mapper::run(const Aig& net, int depth, const Options& options, std::mt19937_64& rng,
                std::uint64_t& work, Parallel* plan) {
  const std::size_t nodes = net.num_nodes();
  options.stop.check();
  prepare(net, options);
  Batch batch;
  batch.prepare(net, options, plan);
  pass(net, options, 0, rng, work, &batch);
  require(net, depth);
  for (int i = 0; i < options.flow_passes + options.exact_passes; ++i) {
    // Users in the choice count more than those in the old circuit.
    for (std::size_t k = 0; k < nodes; ++k)
      users_[k] = (users_[k] + 2 * static_cast<float>(refs_[k])) / 3;
    pass(net, options, i < options.flow_passes ? 1 : 2, rng, work, &batch);
    require(net, depth);
  }
  work += 100 * nodes;
  return build(net);
}

int Mapper::arrival(const Cut& cut) const {
  const Form& f = forms_[cut.form];
  return cut.phase == 2 ? tree_arrival(cut, f) : phase_arrival(cut, f, cut.phase);
}

// Finds the cuts and the points of every gate, from the inputs up.
void Mapper::enumerate(const Aig& net, std::size_t points, const Options& options,
                       std::mt19937_64& rng, std::uint64_t& work) {
  const auto limit = static_cast<std::size_t>(options.cuts);
  const int leaves = std::clamp(options.leaves, 2, kLeaves);
  std::uint64_t merges = 0, rated = 0, timed = 0;
  std::vector<Table> signatures;  // of the cuts found
  std::vector<Point> curve;
  const auto point = [&](int k, std::size_t i) -> const Point& {
    const auto at = static_cast<std::size_t>(k);
    return points_[at * point_stride_ + std::min<std::size_t>(i, pointed_[at] - 1u)];
  };
  // Keeps the points that no other one beats, and of too many those that save the most.
  const auto insert = [&](const Point& p) {
    std::size_t at = 0;
    while (at < curve.size() && curve[at].cut.arrival <= p.cut.arrival) {
      if (curve[at].cut.area <= p.cut.area) return;
      ++at;
    }
    if (at > 0 && curve[at - 1].cut.arrival == p.cut.arrival) --at;
    std::size_t to = at;
    while (to < curve.size() && curve[to].cut.area >= p.cut.area) ++to;
    curve.erase(curve.begin() + static_cast<std::ptrdiff_t>(at),
                curve.begin() + static_cast<std::ptrdiff_t>(to));
    curve.insert(curve.begin() + static_cast<std::ptrdiff_t>(at), p);
    if (curve.size() <= points) return;
    std::size_t least = 1;
    float loss = 0;
    for (std::size_t i = 1; i + 1 < curve.size(); ++i) {
      // Area lost at the arrivals from this point up to the next one.
      const float lost = (curve[i - 1].cut.area - curve[i].cut.area) *
                         static_cast<float>(curve[i + 1].cut.arrival - curve[i].cut.arrival);
      if (i == 1 || lost < loss) {
        least = i;
        loss = lost;
      }
    }
    curve.erase(curve.begin() + static_cast<std::ptrdiff_t>(least));
  };
  for (NodeId node = net.first_and(); node < net.num_nodes(); ++node) {
    if ((node & 255) == 0) options.stop.check();
    const auto k = static_cast<std::size_t>(node);
    const std::array<Lit, 2> in{net.fanin0[k], net.fanin1[k]};
    const auto cuts = [&](Lit x) {
      const auto at = static_cast<std::size_t>(index(x));
      return std::span<const Cut>(&cuts_[at * stride_], kept_[at]);
    };
    const unsigned inverted = (in[0] & 1) | (in[1] & 1) << 1;
    found_.clear();
    signatures.clear();
    curve.clear();
    // Cuts by the area of their cheapest version, with a price for its levels.
    const auto worse = [](const Cut& x, const Cut& y) { return x.area < y.area; };
    const auto price = [&](Cut& c) {
      const double noise =
          options.noise > 0 ? 1 + options.noise * (static_cast<double>(rng() >> 11) * 0x1p-53) : 1;
      std::size_t most = 1;
      for (int i = 0; i < c.size; ++i)
        most = std::max<std::size_t>(most, pointed_[static_cast<std::size_t>(c.leaf[i])]);
      float lowest = 0;
      std::int16_t earliest = 0;
      for (std::size_t j = 0; j < most; ++j) {
        Point p;
        for (int i = 0; i < c.size; ++i) arrival_[c.leaf[i]] = point(c.leaf[i], j).cut.arrival;
        rate(c, -1);
        ++rated;
        // Leaves with time left take their cheaper points.
        double area = forms_[c.form].gates[c.phase];
        const int goal = c.arrival;
        for (int i = 0; i < c.size; ++i) {
          const int leaf = c.leaf[i];
          const std::size_t n = pointed_[static_cast<std::size_t>(leaf)];
          std::size_t at = std::min(j, n - 1);
          for (std::size_t up = n - 1; up > at; --up) {
            arrival_[leaf] = point(leaf, up).cut.arrival;
            ++timed;
            if (arrival_[leaf] < goal && arrival(c) <= goal) {
              at = up;
              break;
            }
          }
          arrival_[leaf] = point(leaf, at).cut.arrival;
          area += point(leaf, at).flow;
          p.leaf_arrival[static_cast<std::size_t>(i)] = static_cast<std::int16_t>(arrival_[leaf]);
        }
        p.cut = c;
        p.cut.area = static_cast<float>(area * noise);
        insert(p);
        lowest = j == 0 ? p.cut.area : std::min(lowest, p.cut.area);
        if (j == 0) earliest = c.arrival;
      }
      c.area = lowest;
      c.arrival = earliest;
    };
    merges += cuts(in[0]).size() * cuts(in[1]).size();
    for (const Cut& x : cuts(in[0]))
      for (const Cut& y : cuts(in[1])) {
        if (std::popcount(x.signature | y.signature) > leaves) continue;
        Cut c;
        Places at;
        if (!join(x, y, leaves, c, at)) continue;
        // Signatures rule out most pairs, so they lie together.
        const auto inside = [](const Cut& p, const Cut& q) {
          return p.size <= q.size && std::includes(q.leaf.begin(), q.leaf.begin() + q.size,
                                                   p.leaf.begin(), p.leaf.begin() + p.size);
        };
        const std::size_t count = found_.size();
        bool useless = false, better = false;
        for (std::size_t i = 0; i < count && !useless; ++i) {
          useless = !(signatures[i] & ~c.signature) && inside(found_[i], c);
          better |= !(c.signature & ~signatures[i]);
        }
        if (useless) continue;
        if (better) {
          std::size_t to = 0;
          for (std::size_t i = 0; i < count; ++i) {
            if (!(c.signature & ~signatures[i]) && inside(c, found_[i])) continue;
            if (to != i) {
              found_[to] = found_[i];
              signatures[to] = signatures[i];
            }
            ++to;
          }
          found_.resize(to);
          signatures.resize(to);
        }
        c.table = conjunction(x, y, inverted, at);
        c.form = form(c.table);
        price(c);
        found_.push_back(c);
        signatures.push_back(c.signature);
      }
    // The cuts of the points stay, then mostly the earliest: larger cuts above may need them to
    // save a level. The cheapest others fill the rest.
    for (const Point& p : curve)
      for (Cut& c : found_)
        if (c.signature == p.cut.signature && c.leaf == p.cut.leaf && c.size == p.cut.size)
          c.area = -1;
    if (found_.size() > limit) {
      const auto early = found_.begin() + static_cast<std::ptrdiff_t>(limit * 9 / 10);
      std::partial_sort(found_.begin(), early, found_.end(), [](const Cut& x, const Cut& y) {
        return x.arrival != y.arrival ? x.arrival < y.arrival : x.area < y.area;
      });
      for (auto c = found_.begin(); c != early; ++c) c->area = std::min(c->area, -0.5f);
    }
    std::sort(found_.begin(), found_.end(), worse);
    if (found_.size() > limit) found_.resize(limit);
    std::copy(found_.begin(), found_.end(), &cuts_[k * stride_]);
    Cut self;
    self.size = 1;
    self.leaf[0] = static_cast<int>(k);
    self.table = kMasks[0];
    self.signature = Table{1} << (k & 63);
    cuts_[k * stride_ + found_.size()] = self;
    kept_[k] = static_cast<std::uint8_t>(found_.size() + 1);
    for (Point& p : curve) p.flow = p.cut.area / std::max(1.0f, users_[k]);
    std::copy(curve.begin(), curve.end(), &points_[k * point_stride_]);
    pointed_[k] = static_cast<std::uint8_t>(curve.size());
  }
  work += 15 * merges + 40 * rated + 15 * timed;
}

// Picks the cheapest point of every gate that is early enough, from the outputs down.
void Mapper::select(const Aig& net, int depth) {
  const auto first = [&](Lit x) {
    return points_[static_cast<std::size_t>(index(x)) * point_stride_].cut.arrival;
  };
  for (Lit x : net.pos) depth = std::max<int>(depth, first(x));
  std::fill(required_.begin(), required_.end(), SHRT_MAX);
  std::fill(refs_.begin(), refs_.end(), 0);
  for (Lit x : net.pos) {
    required_[index(x)] = depth;
    ++refs_[index(x)];
  }
  for (NodeId k = net.num_nodes(); k-- > net.first_and();) {
    const Point* p = &points_[k * point_stride_];
    for (std::size_t i = pointed_[k]; --i > 0;)
      if (p[i].cut.arrival <= required_[k]) {
        p += i;
        break;
      }
    const Cut& c = best_[k] = p->cut;
    if (!refs_[k]) continue;
    for (std::size_t i = 0; i < c.size; ++i) arrival_[c.leaf[i]] = p->leaf_arrival[i];
    const auto span = spans(c);
    for (std::size_t i = 0; i < c.size; ++i) {
      ++refs_[c.leaf[i]];
      int& need = required_[c.leaf[i]];
      need = std::min(need, required_[k] - span[i]);
    }
  }
  for (NodeId k = 0; k < net.first_and(); ++k) arrival_[k] = 0;
  for (NodeId k = net.first_and(); k < net.num_nodes(); ++k)
    arrival_[k] = best_[k].arrival = static_cast<std::int16_t>(arrival(best_[k]));
}

// Replaces cuts of the choice by known ones that add fewer gates and are early enough.
void Mapper::refine(const Aig& net, std::uint64_t& work) {
  std::uint64_t rated = 0, walked = 0;
  for (NodeId k = net.first_and(); k < net.num_nodes(); ++k) {
    const bool used = refs_[k] > 0;
    if (used) {
      walked += static_cast<std::uint64_t>(drop(best_[k]));
      Cut best = best_[k];
      rate(best, required_[k]);
      int least = hold(best);
      drop(best);
      walked += static_cast<std::uint64_t>(least);
      for (std::size_t i = 0; i + 1 < kept_[k]; ++i) {
        Cut c = cuts_[k * stride_ + i];
        rate(c, required_[k]);
        ++rated;
        if (c.arrival > required_[k] && c.arrival >= best.arrival) continue;
        const int gates = hold(c);
        drop(c);
        walked += static_cast<std::uint64_t>(gates);
        if (best.arrival > required_[k] || gates < least ||
            (gates == least && c.arrival < best.arrival)) {
          best = c;
          least = gates;
        }
      }
      best_[k] = best;
      hold(best);
    } else {
      best_[k].arrival = static_cast<std::int16_t>(arrival(best_[k]));
    }
    arrival_[k] = best_[k].arrival;
  }
  work += 40 * rated + 5 * walked;
}

void Mapper::run(const Aig& net, const std::vector<int>& goals, int points,
                 const Options& options, std::mt19937_64& rng, std::uint64_t& work,
                 const std::function<bool(Aig)>& take) {
  const std::size_t nodes = net.num_nodes();
  options.stop.check();
  prepare(net, options);
  point_stride_ = static_cast<std::size_t>(points);
  points_.resize(nodes * point_stride_);
  pointed_.assign(nodes, 1);
  for (NodeId k = 0; k < net.first_and(); ++k) points_[k * point_stride_] = Point{};
  enumerate(net, point_stride_, options, rng, work);
  for (int goal : goals) {
    options.stop.check();
    select(net, goal);
    for (int i = 0; i < options.exact_passes; ++i) {
      refine(net, work);
      require(net, goal);
    }
    work += 200 * nodes;
    if (!take(build(net))) return;
  }
}

}  // namespace aig::cpu
