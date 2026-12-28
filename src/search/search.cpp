#include "search/search.hpp"

#include "search/balance.hpp"
#include "search/flows.hpp"
#include "search/mapper.hpp"
#include "search/rewriter.hpp"
#include "search/sweep.hpp"

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cmath>
#include <ctime>
#include <exception>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>

namespace aig::search {
namespace {

double process_cpu() {
  timespec t{};
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
  return static_cast<double>(t.tv_sec) + 1e-9 * static_cast<double>(t.tv_nsec);
}

bool add(Front& front, int depth, const Aig& net) {
  const auto after = front.upper_bound(depth);
  if (after != front.begin() && std::prev(after)->second.num_ands() <= net.num_ands()) return false;
  for (auto it = front.lower_bound(depth); it != front.end();)
    it = it->second.num_ands() >= net.num_ands() ? front.erase(it) : std::next(it);
  front.emplace(depth, net);
  return true;
}

struct Shared {
  Front front;
  std::map<int, double> spent;  // estimated work per depth
  std::vector<std::pair<int, Aig>> starts;
  bool stop = false;
};

struct Worker {
  const Options& options;
  Shared& shared;
  Engine engine;
  Front front;  // the shared front of the last exchange and own finds since
  std::vector<std::pair<int, Aig>> found;
  std::map<int, double> spent, served;  // own view of all work; own work since the exchange
  std::uint64_t next;                   // clock of the next exchange
  std::exception_ptr error;
  // Passes over whole circuits.
  Mapper mapper;
  Rewriter rewriter;
  std::mt19937_64 rng;
  std::map<int, double> rebuilt;  // own work of them per starting depth
  double rebuild_work = 0;
  // Episodes of area steps only: own work per depth, and the size that the last one left.
  std::map<int, std::pair<double, std::uint32_t>> polished;
  double polish_work = 0;

  Worker(const Options& o, Shared& s, int index, const Aig& golden)
      : options(o),
        shared(s),
        engine(o.seed * 1000003 + static_cast<std::uint64_t>(index), golden, o.settings),
        next(0),
        rng(o.seed * 7919 + static_cast<std::uint64_t>(index)) {}

  void start_epoch() {
    // An own circuit as good as the shared one stays, so that the threads remain different.
    Front merged = shared.front;
    for (auto& [depth, net] : merged)
      if (const auto own = front.find(depth);
          own != front.end() && own->second.num_ands() == net.num_ands())
        net = std::move(own->second);
    front = std::move(merged);
    spent = shared.spent;
    next = std::max(next, engine.clock()) + static_cast<std::uint64_t>(options.epoch_ms * 1e6);
  }
  void record() {
    const int depth = engine.depth();
    const auto after = front.upper_bound(depth);
    if (after != front.begin() &&
        static_cast<int>(std::prev(after)->second.num_ands()) <= engine.area())
      return;
    if (!engine.correct()) throw std::logic_error("rewriting changed the function");
    const Aig net = engine.save();
    add(front, depth, net);
    found.emplace_back(depth, net);
  }
  // Replaces the own circuit of this depth by an equally large one, to go on from there later.
  void drift() {
    const auto own = front.find(engine.depth());
    if (own != front.end() && static_cast<int>(own->second.num_ands()) == engine.area()) {
      if (!engine.correct()) throw std::logic_error("rewriting changed the function");
      own->second = engine.save();
    }
  }
  // Smallest known area at this depth, or that of the shallowest circuit.
  int area_near(int depth) const {
    auto it = front.upper_bound(depth);
    if (it != front.begin()) --it;
    return static_cast<int>(it->second.num_ands());
  }

  double uniform() { return static_cast<double>(rng() >> 11) * 0x1p-53; }
  int pick(int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); }
  // Maybe maps the circuit anew, then merges equal gates and rewrites it.
  Aig pass(const Aig& net, std::uint64_t& work) {
    const int depth = static_cast<int>(aig::depth(net));
    Aig result = net;
    if (pick(4)) {
      Mapper::Options o;
      o.leaves = 4 + pick(3);
      o.cuts = o.leaves == 4 ? 8 + pick(9) : 5 + pick(14);
      o.flow_passes = 1 + pick(2);
      o.exact_passes = pick(3);
      o.noise = uniform() < 0.7 ? 0.3 * uniform() : 0;
      const double trees = options.settings.rebuild_trees;
      o.trees = trees > 0 && uniform() < trees;
      const int kind = pick(3);  // as shallow as possible, one level less, or for area only
      int goal = kind == 0 ? 0 : depth - (kind == 1);
      const double between = options.settings.rebuild_between;
      if (kind != 1 && between > 0 && uniform() < between) {
        // Any depth from the shallowest circuit to this one, or from here to the next one.
        const auto after = front.upper_bound(depth);
        const int low = kind == 0 ? front.begin()->first : depth;
        const int next_depth = after == front.end() ? depth * 5 / 4 + 2 : after->first;
        const int high = kind == 0 ? depth : next_depth;
        goal = low + pick(std::max(1, high - low));
      }
      result = mapper.run(result, goal, o, rng, work);
    }
    result = sweep(result, work);
    if (options.settings.rebuild_resub > 0 && uniform() < options.settings.rebuild_resub) {
      squeeze(result, [&](auto&& step) {
        step(work);
        return true;
      });
      return result;
    }
    const int rounds = 1 + pick(4), least = pick(4) ? 0 : 1;
    for (int i = 0; i < rounds; ++i) {
      Rewriter::Options o;
      o.cuts = 6 + pick(7);
      o.least = least;
      if (pick(4) == 0) o.leaves = 6 + pick(6);
      result = rewriter.run(result, 0, o, rng, work);
    }
    return result;
  }
  // Maps the circuit once for several depths and rewrites the most promising results. Returns the
  // best of them compared with the front.
  Aig ladder(const Aig& net, std::uint64_t& work) {
    const Settings& cfg = options.settings;
    const int depth = static_cast<int>(aig::depth(net));
    Mapper::Options o;
    o.leaves = 4 + pick(3);
    o.cuts = o.leaves == 4 ? 8 + pick(9) : 5 + pick(14);
    o.exact_passes = pick(3);
    o.noise = uniform() < 0.7 ? 0.3 * uniform() : 0;
    o.trees = cfg.rebuild_trees > 0 && uniform() < cfg.rebuild_trees;
    // This depth, one less, and others around, of the lengths that the front has.
    std::vector<int> goals{depth, std::max(1, depth - 1)};
    const int low = std::max(1, front.begin()->first - 1);
    const int high = std::max(low + 1, std::min(std::prev(front.end())->first, depth * 3 / 2 + 2));
    for (int i = static_cast<int>(cfg.ladder_goals) - 2; i > 0; --i)
      goals.push_back(low + pick(high - low + 1));
    std::sort(goals.begin(), goals.end());
    goals.erase(std::unique(goals.begin(), goals.end()), goals.end());
    struct Result {
      double ratio;
      Aig net;
    };
    std::vector<Result> results;
    const auto ratio = [&](const Aig& x) {
      return static_cast<double>(x.num_ands()) / area_near(static_cast<int>(aig::depth(x)));
    };
    for (Aig& x : mapper.run(net, goals, static_cast<int>(cfg.ladder_points), o, rng, work)) {
      x = sweep(x, work);
      const double r = ratio(x);
      if (std::none_of(results.begin(), results.end(), [&](const Result& y) {
            return y.net.num_ands() == x.num_ands() && aig::depth(y.net) == aig::depth(x);
          }))
        results.push_back({r, std::move(x)});
    }
    const auto better = [](const Result& x, const Result& y) { return x.ratio < y.ratio; };
    std::stable_sort(results.begin(), results.end(), better);
    if (results.size() > static_cast<std::size_t>(cfg.ladder_kept))
      results.erase(results.begin() + static_cast<std::ptrdiff_t>(cfg.ladder_kept), results.end());
    const int rounds = 1 + pick(4), least = pick(4) ? 0 : 1;
    for (Result& x : results) {
      for (int i = 0; i < rounds; ++i) {
        Rewriter::Options r;
        r.cuts = 6 + pick(7);
        r.least = least;
        if (pick(4) == 0) r.leaves = 6 + pick(6);
        x.net = rewriter.run(x.net, 0, r, rng, work);
      }
      x.ratio = ratio(x.net);
    }
    std::stable_sort(results.begin(), results.end(), better);
    // The caller sees the first one; the others go to the front from here.
    for (std::size_t i = results.size(); i-- > 1;) offer(results[i].net);
    return std::move(results[0].net);
  }
  // Every kind of pass once, cheap ones first, so that a short search has the results of a fixed
  // flow early. The threads share the starting circuits.
  template <class Proceed>
  void open(int index, Proceed proceed) {
    const auto timed = [&](auto&& step) {
      std::uint64_t work = 0;
      step(work);
      engine.advance(work);
      return proceed();
    };
    std::vector<Aig> nets;
    for (const auto& [depth, net] : front) nets.push_back(net);
    const int most = static_cast<int>(options.settings.opening);
    if (static_cast<int>(nets.size()) > most) nets.resize(static_cast<std::size_t>(most));
    const auto rewrite = [&](Aig net, int rounds, std::uint64_t& work) {
      Rewriter::Options o;
      for (int i = 0; i < rounds; ++i) {
        net = rewriter.run(net, 0, o, rng, work);
        offer(net);
      }
      return net;
    };
    const auto polished_front = [&] {
      std::vector<int> depths;
      for (const auto& [depth, net] : front) depths.push_back(depth);
      for (int depth : depths) {
        const auto at = front.find(depth);
        if (at == front.end()) continue;
        engine.load(at->second);
        int low = engine.area();
        for (int dry = 0; dry < static_cast<int>(options.settings.opening_dry); ++dry) {
          if (!proceed()) return false;
          engine.shrink(depth, 0);
          if (engine.area() < low) {
            low = engine.area();
            dry = 0;
          }
        }
        record();
      }
      return true;
    };
    for (std::size_t n = static_cast<std::size_t>(index); n < nets.size();
         n += static_cast<std::size_t>(options.threads)) {
      const Aig& net = nets[n];
      const int depth = static_cast<int>(aig::depth(net));
      if (!timed([&](auto& work) { rewrite(net, 1, work); })) return;
      for (const int leaves : {4, 6}) {
        Mapper::Options o;
        o.leaves = leaves;
        o.exact_passes = 1;
        o.trees = leaves == 6;
        std::vector<int> goals{1, depth - 2, depth - 1, depth, depth + 2, depth * 5 / 4 + 2};
        for (int& goal : goals) goal = std::max(goal, 1);
        std::vector<Aig> results;
        if (!timed([&](auto& work) {
              results = mapper.run(net, goals, static_cast<int>(options.settings.ladder_points), o,
                                   rng, work);
              for (Aig& x : results) {
                x = sweep(x, work);
                offer(x);
              }
            }))
          return;
        for (const Aig& x : results)
          if (!timed([&](auto& work) { rewrite(x, 1, work); })) return;
      }
      if (!polished_front()) return;
    }
  }
  // Area passes of every kind over one circuit, offered to the front one by one.
  template <class Timed>
  bool squeeze(Aig& net, Timed timed) {
    struct Step {
      int leaves, added, least;  // no leaves: balance
    };
    constexpr Step kSteps[] = {{4, -1, 1}, {8, 2, 1}, {4, -1, 0}, {8, 3, 0},  {4, -1, 0}, {8, 3, 0},
                               {0, 0, 0},  {10, -1, 0}, {8, 3, 0}, {4, -1, 0}, {10, 3, 0}};
    for (const Step& s : kSteps)
      if (!timed([&](auto& work) {
            if (s.leaves == 0) {
              net = balance(net, work);
            } else {
              Rewriter::Options o;
              o.leaves = s.leaves;
              o.added = s.added;
              o.least = s.least;
              net = rewriter.run(net, 0, o, rng, work);
            }
            offer(net);
          }))
        return false;
    return true;
  }
  // Maps the starting circuits as shallow as possible, then circuits of the front near their own
  // depth, each time followed by the area passes. The threads differ by their random choices.
  template <class Proceed>
  void open_rounds(int index, Proceed proceed) {
    const auto timed = [&](auto&& step) {
      std::uint64_t work = 0;
      step(work);
      engine.advance(work);
      return proceed();
    };
    std::vector<Aig> nets;
    for (const auto& [depth, net] : front) nets.push_back(net);
    const auto rounds = static_cast<std::size_t>(options.settings.opening_rounds);
    for (std::size_t i = 0; i < rounds; ++i) {
      const std::size_t own = i * static_cast<std::size_t>(options.threads) +
                              static_cast<std::size_t>(index);
      const bool first = own < nets.size();
      Aig net = first ? nets[own]
                      : std::next(front.begin(), pick(static_cast<int>(front.size())))->second;
      Mapper::Options o;
      const int kind = pick(3), depth = static_cast<int>(aig::depth(net));
      o.leaves = first || kind == 0 ? 4 : 5;
      o.cuts = o.leaves == 4 ? 12 : 10;
      o.trees = o.leaves > 4;
      o.exact_passes = first ? 1 : 2;
      o.noise = first ? 0 : 0.15;
      if (!timed([&](auto& work) {
            const int goal = first ? 0 : kind == 0 ? depth : kind == 1 ? depth - 1 : depth + 1;
            net = sweep(mapper.run(net, goal, o, rng, work), work);
            offer(net);
          }))
        return;
      if (!squeeze(net, timed)) return;
    }
  }
  // One of the fixed flows, from one of the starting circuits, for a time that grows with its size.
  template <class Proceed>
  void open_flow(int index, Proceed proceed) {
    const auto which = static_cast<std::size_t>(index);
    const std::size_t from = which / flows().size() % front.size();
    const Aig start = std::next(front.begin(), static_cast<std::ptrdiff_t>(from))->second;
    const int deep = static_cast<int>(aig::depth(start));
    int low = deep;
    std::istringstream line(flows()[which % flows().size()]);
    std::vector<std::string> steps;
    std::size_t again = 0;
    for (std::string x; line >> x;) {
      if (x == "|") again = steps.size();
      else steps.push_back(x);
    }
    const auto share = [&](const char* x) {
      return low + static_cast<int>(std::lround((deep - low) * std::strtod(x, nullptr)));
    };
    const auto end = engine.clock() + static_cast<std::uint64_t>(
        1000.0 * options.settings.opening_flows * start.num_ands());
    Aig net = start;
    for (std::size_t at = 0; engine.clock() < end; ++at) {
      if (at == steps.size()) {
        if (again == 0) return;
        at = again;
      }
      const std::string& step = steps[at];
      const auto has = [&](char x) { return step.find(x) != std::string::npos; };
      std::uint64_t work = 0;
      if (step[0] == 'R') {
        net = start;
      } else if (step[0] == 'X') {
        net = std::next(front.begin(), pick(static_cast<int>(front.size())))->second;
      } else if (step[0] == 'F') {
        const auto after = front.upper_bound(share(step.c_str() + 1));
        net = (after == front.begin() ? after : std::prev(after))->second;
      } else if (step[0] == 'b') {
        net = balance(net, work);
      } else if (step[0] == 'M') {
        Mapper::Options o;
        const std::string goal = step.substr(3, step.rfind(',') - 3);
        o.leaves = step[1] - '0';
        o.cuts = o.leaves == 4 ? 12 : 10;
        o.exact_passes = step[step.rfind(',') + 1] - '0';
        o.trees = has('t');
        o.noise = has('n') ? 0.15 : 0;
        const int depth = goal[0] == 'd'   ? static_cast<int>(aig::depth(net)) +
                                                 std::atoi(goal.c_str() + 1)
                          : goal[0] == 'y' ? share(goal.c_str() + 1)
                          : goal[0] == 'a' ? 1 << 20
                                           : 0;
        net = sweep(mapper.run(net, depth, o, rng, work), work);
      } else {
        Rewriter::Options o;
        o.least = has('z') ? 0 : 1;
        o.keep_depth = !has('k');
        if (step[0] == 'f') o.leaves = 10;
        if (step[0] == 's') {
          o.leaves = std::atoi(step.c_str() + 1);
          o.added = step[step.find(',') + 1] - '0';
        }
        net = rewriter.run(net, 0, o, rng, work);
      }
      low = std::min(low, static_cast<int>(aig::depth(net)));
      if (work > 0) offer(net);
      engine.advance(work);
      if (!proceed()) return;
    }
  }
  bool offer(const Aig& net) {
    const auto after = front.upper_bound(static_cast<int>(aig::depth(net)));
    if (after != front.begin() && std::prev(after)->second.num_ands() <= net.num_ands())
      return false;
    engine.load(net);
    record();
    return true;
  }
  // Passes from the circuit of the depth that had the least work, until nothing improves.
  template <class Proceed>
  void rebuild(Proceed proceed) {
    int from = 0;
    double least = 1e300;
    for (const auto& [depth, net] : front) {
      const double t = (rebuilt[depth] + 1) * depth * (1 + 0.1 * uniform());
      if (t < least) {
        least = t;
        from = depth;
      }
    }
    Aig net = front.at(from);
    for (int left = static_cast<int>(options.settings.rebuild_steps); left > 0 && proceed();
         --left) {
      const auto began = engine.clock();
      std::uint64_t work = 0;
      const double share = options.settings.ladder;
      net = share > 0 && uniform() < share ? ladder(net, work) : pass(net, work);
      engine.advance(work);
      if (offer(net)) {
        left = static_cast<int>(options.settings.rebuild_steps) + 1;
      }
      const auto spent_now = static_cast<double>(engine.clock() - began);
      rebuild_work += spent_now;
      rebuilt[from] += spent_now;
    }
  }

  // Area steps on the loaded circuit until they run dry, at most `goal` deep.
  template <class Proceed>
  void shrink(int goal, Proceed proceed) {
    const Settings& cfg = options.settings;
    const auto uphill = static_cast<int>(cfg.uphill);
    int low = engine.area();
    for (int dry = 0; dry < static_cast<int>(cfg.patience) && proceed();) {
      int slack = engine.uniform() < cfg.uphill_probability ? engine.pick(uphill + 1) : 0;
      if (engine.area() + slack > low + uphill) slack = 0;
      engine.shrink(goal, slack);
      if (engine.area() < low) {
        low = engine.area();
        dry = 0;
        record();
      } else {
        ++dry;
      }
    }
    record();
    if (engine.uniform() < cfg.drift_probability) drift();
  }
  // Nothing but area steps, on the circuit of the depth that had the least work of this kind
  // since anything else made it smaller.
  template <class Proceed>
  void polish(Proceed proceed) {
    int from = 0;
    double least = 1e300;
    for (const auto& [depth, net] : front) {
      auto& [work, size] = polished[depth];
      if (net.num_ands() != size) work = 0;
      size = net.num_ands();
      const double t = (work + 1) * depth * (1 + 0.1 * uniform());
      if (t < least) {
        least = t;
        from = depth;
      }
    }
    const auto began = engine.clock();
    engine.load(front.at(from));
    shrink(from, proceed);
    const auto work = static_cast<double>(engine.clock() - began);
    polish_work += work;
    auto& [total, size] = polished[from];
    total += work;
    if (const auto it = front.find(from); it != front.end()) size = it->second.num_ands();
  }

  // Whether the passes over whole circuits or the area steps are behind their share.
  bool behind(double share, double work) const {
    return share > 0 && work <= share * static_cast<double>(engine.clock());
  }
  bool behind() const {
    return behind(options.settings.rebuild, rebuild_work) ||
           behind(options.settings.polish, polish_work);
  }
  template <class Proceed>
  void serve(Proceed proceed) {
    if (behind(options.settings.rebuild, rebuild_work))
      rebuild(proceed);
    else
      polish(proceed);
  }

  // Runs until exchange() returns false.
  template <class Exchange>
  void run(int index, Exchange exchange) {
    const Settings& cfg = options.settings;
    bool going = true;
    const auto proceed = [&] {
      while (going && engine.clock() >= next) going = exchange();
      return going;
    };
    if (cfg.opening >= 1 && front.begin()->second.num_ands() > 0) open(index, proceed);
    if (cfg.opening_flows > 0 && front.begin()->second.num_ands() > 0) open_flow(index, proceed);
    if (cfg.opening_rounds >= 1 && front.begin()->second.num_ands() > 0)
      open_rounds(index, proceed);
    while (proceed()) {
      if (front.begin()->second.num_ands() == 0) {  // wires only: nothing to improve
        engine.advance(next - engine.clock());
        continue;
      }
      if (behind()) {
        serve(proceed);
        continue;
      }
      // Choose a depth by work done against its weight, down to one below the front.
      const int least = front.begin()->first;
      const int most = std::min(options.max_depth, std::prev(front.end())->first);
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
        net = &shared.starts[engine.pick(static_cast<int>(shared.starts.size()))].second;
      std::uint64_t began = engine.clock();
      engine.load(*net);
      if (engine.uniform() < cfg.remap_probability) {
        engine.remap(goal);
        record();
      }
      const double exchange_rate =
          cfg.exchange_low * std::pow(cfg.exchange_high / cfg.exchange_low, engine.uniform());
      int aim = engine.depth();
      bool ok = true;
      int retries = static_cast<int>(cfg.retries);
      while (engine.depth() > goal && proceed()) {
        if (cfg.pause > 0 && behind()) {
          const auto stopped = engine.clock();
          const Aig held = engine.save();
          while (behind() && proceed()) serve(proceed);
          if (!going) break;
          engine.load(held);
          began += engine.clock() - stopped;
        }
        const int depth = engine.depth();
        if (depth <= aim) aim = depth - 1 - static_cast<int>(cfg.stride * depth * engine.uniform());
        const bool stuck = !engine.deepen(std::max(goal, aim), exchange_rate);
        if (stuck && retries-- > 0) {
          // Change the structure and go on from there.
          if (cfg.retry_moves >= 1)
            engine.shake(1 + engine.pick(static_cast<int>(cfg.retry_moves)));
          for (int i = static_cast<int>(cfg.retry_walk); i > 0; --i)
            engine.shrink(engine.depth(), engine.pick(static_cast<int>(cfg.uphill) + 1));
          if (engine.depth() < depth) record();
          continue;
        }
        if (stuck || engine.area() > cfg.growth * std::max(1, area_near(depth - 1))) {
          ok = false;
          break;
        }
        for (int i = static_cast<int>(cfg.cleanup); i > 0; --i)
          engine.shrink(std::max(goal, aim), 0);
        if (engine.depth() < depth) record();
      }
      if (ok && going) {
        shrink(goal, proceed);
      }
      const auto work = static_cast<double>(engine.clock() - began);
      spent[served_depth] += work;
      served[served_depth] += work;
    }
  }
};

}  // namespace

Front search(const std::vector<Aig>& starts, const Options& options, Report* report) {
  if (starts.empty()) throw std::invalid_argument("no starting circuit");
  if (starts[0].num_pis > kMaxInputs) throw std::invalid_argument("too many inputs");
  if (options.threads < 1 || !(options.epoch_ms > 0 && options.epoch_ms < 1e9))
    throw std::invalid_argument("threads and epoch must be positive");
  if (!options.epochs && !(options.cpu_seconds > 0) && !(options.wall_seconds > 0))
    throw std::invalid_argument("the search needs a limit");
  const double cpu_start = process_cpu();
  const auto wall_start = std::chrono::steady_clock::now();
  const auto wall = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
  };

  Shared shared;
  const auto start = [&](const Engine& e) {
    shared.starts.emplace_back(e.depth(), e.save());
    add(shared.front, e.depth(), shared.starts.back().second);
  };
  if (starts.size() > 1) {
    Engine e(options.seed, starts[0], options.settings);
    for (const Aig& net : starts) {
      e.load(net);
      if (!e.correct()) throw std::invalid_argument("starting circuits differ in function");
      start(e);
    }
  }
  std::vector<std::optional<Worker>> workers(static_cast<std::size_t>(options.threads));
  std::uint64_t epochs = 0;
  std::exception_ptr error;
  // Runs alone, between epochs.
  const auto merge = [&]() noexcept {
    try {
      for (auto& w : workers)
        if (w->error && !error) error = w->error;
      // Work that ended after a limit does not count.
      const auto over = [](double now, double limit) { return limit > 0 && now >= limit; };
      if (error || over(process_cpu(), options.cpu_seconds) || over(wall(), options.wall_seconds)) {
        shared.stop = true;
        return;
      }
      for (auto& w : workers) {
        for (const auto& [depth, net] : w->found) add(shared.front, depth, net);
        for (const auto& [depth, work] : w->served) shared.spent[depth] += work;
        w->found.clear();
        w->served.clear();
      }
    } catch (...) {
      error = std::current_exception();
    }
    ++epochs;
    shared.stop = error || (options.epochs && epochs >= options.epochs);
  };
  std::barrier barrier(options.threads, merge);
  std::barrier ready(options.threads);
  const auto body = [&](int index) {
    std::optional<Worker>& w = workers[static_cast<std::size_t>(index)];
    // Memory of an engine is touched first by its own thread.
    std::exception_ptr failed;
    try {
      w.emplace(options, shared, index, starts[0]);
      if (index == 0 && starts.size() == 1) start(w->engine);  // it holds this circuit already
    } catch (...) {
      failed = std::current_exception();
    }
    if (failed) std::rethrow_exception(failed);  // out of memory: nothing to salvage
    ready.arrive_and_wait();
    const auto exchange = [&] {
      barrier.arrive_and_wait();
      if (shared.stop) return false;
      w->start_epoch();
      return true;
    };
    w->start_epoch();
    try {
      w->run(index, exchange);
    } catch (...) {
      w->error = std::current_exception();
      barrier.arrive_and_wait();  // merge() sees the error and stops everyone
    }
  };
  {
    std::vector<std::jthread> threads;
    for (int i = 0; i < options.threads; ++i) threads.emplace_back(body, i);
  }
  if (error) std::rethrow_exception(error);
  if (report) {
    report->epochs = epochs;
    report->cpu_seconds = process_cpu() - cpu_start;
    report->wall_seconds = wall();
    for (const auto& w : workers) report->threads.push_back(w->engine.counts());
  }
  return shared.front;
}

bool equivalent(const Aig& a, const Aig& b) {
  if (a.num_pis != b.num_pis || a.num_pos() != b.num_pos() || a.num_pis > kMaxInputs) return false;
  constexpr std::size_t kWords = 16;
  const std::size_t words = table_words(a.num_pis);
  const auto simulate = [](const Aig& g, std::size_t from, std::vector<Word>& t) {
    static constexpr Word kMask[] = {0xaaaaaaaaaaaaaaaaull, 0xccccccccccccccccull,
                                     0xf0f0f0f0f0f0f0f0ull, 0xff00ff00ff00ff00ull,
                                     0xffff0000ffff0000ull, 0xffffffff00000000ull};
    t.assign(g.num_nodes() * kWords, 0);
    for (NodeId k = 1; k < g.num_nodes(); ++k)
      for (std::size_t w = 0; w < kWords; ++w)
        if (g.is_pi(k)) {
          t[k * kWords + w] = k <= 6 ? kMask[k - 1] : Word{0} - ((from + w) >> (k - 7) & 1);
        } else {
          const Lit x = g.fanin0[k], y = g.fanin1[k];
          t[k * kWords + w] = (t[lit_id(x) * kWords + w] ^ (Word{0} - (x & 1))) &
                              (t[lit_id(y) * kWords + w] ^ (Word{0} - (y & 1)));
        }
  };
  std::vector<Word> s, t;
  for (std::size_t from = 0; from < words; from += kWords) {
    simulate(a, from, s);
    simulate(b, from, t);
    for (std::size_t o = 0; o < a.pos.size(); ++o)
      for (std::size_t w = 0; w < kWords; ++w)
        if ((s[lit_id(a.pos[o]) * kWords + w] ^ (Word{0} - (a.pos[o] & 1))) !=
            (t[lit_id(b.pos[o]) * kWords + w] ^ (Word{0} - (b.pos[o] & 1))))
          return false;
  }
  return true;
}

}  // namespace aig::search
