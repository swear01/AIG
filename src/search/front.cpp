#include "search/front.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>

#include "cpu/sweep.hpp"
#include "search/search.hpp"

namespace aig::search {

bool keep(Front& front, const Aig& reference, const Aig& candidate,
          KeepStats* stats) {
  if (!equivalent(reference, candidate))
    throw std::invalid_argument("front candidate differs from the reference");
  // Sweep a copy, never the live graph. Keep the verified original if a
  // digest match would change the function. Preserve ordering on equal area.
  std::uint64_t work = 0;
  const Aig compact = cpu::sweep(candidate, work);
  if (stats) stats->work += work;
  if (compact.num_ands() < candidate.num_ands()) {
    if (equivalent(reference, compact))
      return add_verified(front, static_cast<int>(aig::depth(compact)), compact);
    if (stats) ++stats->rejected;
  }
  return add_verified(front, static_cast<int>(aig::depth(candidate)), candidate);
}

bool add_verified(Front& front, int depth, const Aig& net) {
  const auto after = front.upper_bound(depth);
  if (after != front.begin() && std::prev(after)->second.num_ands() <= net.num_ands()) return false;
  // Copy before pruning: a failed allocation must leave the verified front intact.
  const auto at = front.insert_or_assign(depth, Aig(net)).first;
  for (auto it = std::next(at); it != front.end() && it->second.num_ands() >= at->second.num_ands();)
    it = front.erase(it);
  return true;
}

Selection pick(const Front& front, const Starts& starts, std::map<int, double>& spent,
               int max_depth, const Settings& cfg, Engine& engine) {
  if (front.empty() || starts.empty()) throw std::invalid_argument("pick needs a front and starts");
  // Choose a depth by work done against its weight, down to one below the front.
  const int least = front.begin()->first;
  const int most = std::min(max_depth, std::prev(front.end())->first);
  int goal = std::max(1, least - 1);
  double lowest = 1e300;
  for (int d = goal, last = std::max(goal, most); d <= last; ++d) {
    const double t = spent[d] * std::pow(d, cfg.depth_bias) * (1 + 0.1 * engine.uniform());
    if (t < lowest) {
      lowest = t;
      goal = d;
    }
  }
  const int served_depth = goal;
  // Start from this depth, or push down a circuit that is a few levels deeper.
  auto from = front.upper_bound(goal + engine.pick(static_cast<int>(cfg.reach) + 1));
  if (from != front.begin()) --from;
  const Aig* net = &from->second;
  if (engine.uniform() < cfg.dive_probability) goal = 1;
  if (engine.uniform() < cfg.start_probability)
    net = &starts[engine.pick(static_cast<int>(starts.size()))].second;
  return {served_depth, goal, *net};
}

}  // namespace aig::search
