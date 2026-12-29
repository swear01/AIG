#include "cpu/blend.hpp"

#include <algorithm>
#include <climits>

#include "cpu/sweep.hpp"

namespace aig::cpu {
namespace {

// One way to build a function: x & y, or its complement.
struct Way {
  int x, y;
  bool inverted;
};

class Blend {
 public:
  Blend(const std::vector<Aig>& versions, std::uint64_t& work, const Stop& stop) {
    // All versions side by side over the same inputs.
    const Aig& first = versions.front();
    Aig all = Aig::with_inputs(first.num_pis);
    std::vector<NodeId> order;
    std::vector<Lit> map;
    for (const Aig& v : versions) {
      stop.check();
      map.assign(v.num_nodes(), 0);
      for (NodeId k = 0; k < v.first_and(); ++k) map[k] = make_lit(k);
      // By level, so that the shallowest gate of a function comes first.
      for (NodeId k : needed_gates(v, true)) {
        const Lit x = map[lit_id(v.fanin0[k])] ^ (v.fanin0[k] & 1);
        const Lit y = map[lit_id(v.fanin1[k])] ^ (v.fanin1[k] & 1);
        map[k] = all.add_and(std::min(x, y), std::max(x, y));
        order.push_back(lit_id(map[k]));
      }
      if (&v == &first)
        for (Lit x : v.pos) all.add_po(map[lit_id(x)] ^ (x & 1));
    }
    inputs_ = static_cast<int>(first.num_pis);
    const std::vector<int> twin = twins(all, order, work, stop);
    const std::size_t n = all.num_nodes();
    // A function goes by the number of its first node. The ways of that node come first; their
    // operands have lower numbers, so the circuit of all first ways has no cycle.
    std::vector<std::vector<Way>> ways(n);
    for (NodeId k : order) {
      const int c = twin[k] >> 1;
      int x = twin[lit_id(all.fanin0[k])] ^ static_cast<int>(all.fanin0[k] & 1);
      int y = twin[lit_id(all.fanin1[k])] ^ static_cast<int>(all.fanin1[k] & 1);
      if (c <= inputs_ || x >> 1 == c || y >> 1 == c || x < 2 || y < 2) continue;
      if (x > y) std::swap(x, y);
      auto& list = ways[static_cast<std::size_t>(c)];
      if (std::none_of(list.begin(), list.end(),
                       [&](const Way& w) { return w.x == x && w.y == y; }))
        list.push_back({x, y, (twin[k] & 1) != 0});
    }
    start_.assign(n + 1, 0);
    for (std::size_t k = 0; k < n; ++k) {
      start_[k + 1] = start_[k] + static_cast<int>(ways[k].size());
      ways_.insert(ways_.end(), ways[k].begin(), ways[k].end());
    }
    for (Lit x : all.pos) outs_.push_back(twin[lit_id(x)] ^ static_cast<int>(x & 1));
    way_.assign(n, 0);
    level_.assign(n, 0);
    refs_.assign(n, 0);
    users_.resize(n);
    mark_.assign(n, 0);
    for (int k = inputs_ + 1; k < static_cast<int>(n); ++k)
      if (count(k)) {
        way_[k] = start_[k];
        attach(k);
        level_[k] = level_of(ways_[way_[k]]);
      }
    for (int x : outs_)
      if (refs_[x >> 1]++ == 0) hold(x >> 1);
    work += 150 * n;
  }

  Aig run(int limit, std::mt19937_64& rng, std::uint64_t& work, const Stop& stop) {
    for (int x : outs_) limit = std::max(limit, level_[x >> 1]);
    std::vector<int> open;
    for (int round = 0; round < 8; ++round) {
      stop.check();
      require(limit);
      open.clear();
      for (int k = inputs_ + 1; k < static_cast<int>(level_.size()); ++k)
        if (refs_[k] && count(k) > 1) open.push_back(k);
      // Any order works; from the inputs up finds shared logic first.
      std::stable_sort(open.begin(), open.end(),
                       [&](int x, int y) { return level_[x] < level_[y]; });
      int saved = 0;
      for (int k : open)
        if (refs_[k]) saved += improve(k, rng);
      work += 40 * steps_ + 20 * level_.size();
      steps_ = 0;
      if (saved * 2000 < static_cast<int>(open.size()) + 1000) break;
    }
    return build();
  }

 private:
  int count(int k) const { return start_[k + 1] - start_[k]; }
  int level_of(const Way& w) const { return 1 + std::max(level_[w.x >> 1], level_[w.y >> 1]); }
  void attach(int k) {
    const Way& w = ways_[way_[k]];
    users_[w.x >> 1].push_back(k);
    users_[w.y >> 1].push_back(k);
  }
  void detach(int k) {
    const Way& w = ways_[way_[k]];
    for (int c : {w.x >> 1, w.y >> 1}) {
      auto& list = users_[c];
      *std::find(list.begin(), list.end(), k) = list.back();
      list.pop_back();
    }
  }
  // Gates that function k adds to the circuit, itself included, and the same when it leaves.
  int hold(int k) {
    if (k <= inputs_) return 0;
    int gates = 0;
    stack_.assign(1, k);
    while (!stack_.empty()) {
      const int c = stack_.back();
      stack_.pop_back();
      ++gates;
      ++steps_;
      const Way& w = ways_[way_[c]];
      for (int o : {w.x >> 1, w.y >> 1})
        if (refs_[o]++ == 0 && o > inputs_) stack_.push_back(o);
    }
    return gates;
  }
  int drop(int k) {
    int gates = 0;
    stack_.assign(1, k);
    while (!stack_.empty()) {
      const int c = stack_.back();
      stack_.pop_back();
      ++gates;
      ++steps_;
      const Way& w = ways_[way_[c]];
      for (int o : {w.x >> 1, w.y >> 1})
        if (--refs_[o] == 0 && o > inputs_) stack_.push_back(o);
    }
    return gates;
  }
  // Whether the present circuit builds one of the operands of a way from function k.
  bool closes_cycle(int k, const Way& w) {
    ++stamp_;
    stack_.clear();
    const auto visit = [&](int c) {
      if (level_[c] < level_[k] || mark_[c] == stamp_) return;
      mark_[c] = stamp_;
      stack_.push_back(c);
    };
    visit(w.x >> 1);
    visit(w.y >> 1);
    while (!stack_.empty()) {
      const int c = stack_.back();
      stack_.pop_back();
      ++steps_;
      if (c == k) return true;
      const Way& v = ways_[way_[c]];
      visit(v.x >> 1);
      visit(v.y >> 1);
    }
    return false;
  }
  // Levels of everything above function k after its way changed.
  void relevel(int k) {
    stack_.assign(1, k);
    while (!stack_.empty()) {
      const int c = stack_.back();
      stack_.pop_back();
      ++steps_;
      const int level = level_of(ways_[way_[c]]);
      if (level == level_[c]) continue;
      level_[c] = level;
      stack_.insert(stack_.end(), users_[c].begin(), users_[c].end());
    }
  }
  void require(int limit) {
    required_.assign(level_.size(), INT_MAX);
    std::vector<int> order;
    for (int k = inputs_ + 1; k < static_cast<int>(level_.size()); ++k)
      if (refs_[k]) order.push_back(k);
    std::sort(order.begin(), order.end(), [&](int x, int y) { return level_[x] > level_[y]; });
    for (int x : outs_) required_[x >> 1] = limit;
    for (int k : order) {
      const Way& w = ways_[way_[k]];
      for (int o : {w.x >> 1, w.y >> 1}) required_[o] = std::min(required_[o], required_[k] - 1);
    }
  }
  void tighten(int k) {
    stack_.assign(1, k);
    while (!stack_.empty()) {
      const int c = stack_.back();
      stack_.pop_back();
      ++steps_;
      const Way& w = ways_[way_[c]];
      for (int o : {w.x >> 1, w.y >> 1})
        if (o > inputs_ && required_[o] > required_[c] - 1) {
          required_[o] = required_[c] - 1;
          stack_.push_back(o);
        }
    }
  }
  int improve(int k, std::mt19937_64& rng) {
    const int old = way_[k], before = drop(k);
    int best = old, least = before;
    const int n = count(k), from = static_cast<int>(rng() % static_cast<unsigned>(n));
    for (int i = 0; i < n; ++i) {
      const int w = start_[k] + (from + i) % n;
      if (w == old || level_of(ways_[w]) > required_[k] || closes_cycle(k, ways_[w])) continue;
      way_[k] = w;
      const int gates = hold(k);
      drop(k);
      // An equal way changes the circuit, which may help its neighbours.
      if (gates < least || (gates == least && best == old)) {
        best = w;
        least = gates;
      }
    }
    way_[k] = old;
    if (best != old) {
      detach(k);
      way_[k] = best;
      attach(k);
      relevel(k);
    }
    hold(k);
    if (best != old) tighten(k);
    return before - least;
  }
  Aig build() const {
    Aig net = Aig::with_inputs(static_cast<std::uint32_t>(inputs_));
    std::vector<int> order;
    for (int k = inputs_ + 1; k < static_cast<int>(level_.size()); ++k)
      if (refs_[k]) order.push_back(k);
    std::stable_sort(order.begin(), order.end(),
                     [&](int x, int y) { return level_[x] < level_[y]; });
    std::vector<Lit> made(level_.size(), 0);
    for (int k = 0; k <= inputs_; ++k) made[k] = make_lit(static_cast<NodeId>(k));
    const auto lit = [&](int x) { return made[x >> 1] ^ static_cast<Lit>(x & 1); };
    for (int k : order) {
      const Way& w = ways_[way_[k]];
      const Lit x = lit(w.x), y = lit(w.y);
      made[k] = net.add_and(std::min(x, y), std::max(x, y)) ^ static_cast<Lit>(w.inverted);
    }
    for (int x : outs_) net.add_po(lit(x));
    return net;
  }

  int inputs_ = 0;
  std::vector<int> start_;  // of the ways of each function, in ways_
  std::vector<Way> ways_;
  std::vector<int> outs_, way_, level_, refs_, required_, stack_;
  std::vector<std::vector<int>> users_;  // functions whose present way uses this one
  std::vector<unsigned> mark_;
  unsigned stamp_ = 0;
  std::uint64_t steps_ = 0;
};

}  // namespace

Aig blend(const std::vector<Aig>& versions, int depth, std::mt19937_64& rng,
          std::uint64_t& work, const Stop& stop) {
  return Blend(versions, work, stop).run(depth, rng, work, stop);
}

}  // namespace aig::cpu
