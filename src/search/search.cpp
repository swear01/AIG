#include "search/search.hpp"

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cmath>
#include <ctime>
#include <exception>
#include <mutex>
#include <optional>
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
  std::vector<int> running;     // depth served by each thread at the last exchange, or 0
  std::vector<std::pair<int, Aig>> starts;
  bool stop = false;
};

// A depth episode that waits for its next turn.
struct Paused {
  Aig net;
  int goal, aim, retries, kind, lead;
  double exchange_rate;
};

struct Worker {
  const Options& options;
  Shared& shared;
  Engine engine;
  Front front;  // the shared front of the last exchange and own finds since
  std::vector<std::pair<int, Aig>> found;
  std::map<int, double> spent, served;  // own view of all work; own work since the exchange
  int index, depth_served = 0;          // thread; depth of the running episode
  std::uint64_t charged = 0;            // clock up to which that episode is in served
  std::uint64_t next;                   // clock of the next exchange
  std::map<std::pair<int, int>, std::array<double, 4>> yields;
  double gained = 0;
  std::map<int, Paused> paused;  // by the depth they serve
  std::exception_ptr error;

  Worker(const Options& o, Shared& s, int i, const Aig& golden)
      : options(o),
        shared(s),
        engine(o.seed * 1000003 + static_cast<std::uint64_t>(i), golden, o.settings),
        index(i),
        next(0) {}

  void start_epoch() {
    // An own circuit as good as the shared one stays, so that the threads remain different.
    Front merged = shared.front;
    for (auto& [depth, net] : merged)
      if (const auto own = front.find(depth);
          own != front.end() && own->second.num_ands() == net.num_ands())
        net = std::move(own->second);
    front = std::move(merged);
    spent = shared.spent;
    // What the others will add before the next exchange.
    if (options.settings.interleave > 0)
      for (std::size_t i = 0; i < shared.running.size(); ++i)
        if (static_cast<int>(i) != index && shared.running[i])
          spent[shared.running[i]] += options.epoch_ms * 1e6;
    next = std::max(next, engine.clock()) + static_cast<std::uint64_t>(options.epoch_ms * 1e6);
  }
  void record() {
    const int depth = engine.depth();
    const auto after = front.upper_bound(depth);
    if (after != front.begin() &&
        static_cast<int>(std::prev(after)->second.num_ands()) <= engine.area())
      return;
    if (!engine.correct()) throw std::logic_error("rewriting changed the function");
    for (auto it = after; ; ++it) {
      const int from = it == after ? depth : std::prev(it)->first;
      const int to = it == front.end() ? from + 1 : it->first;
      const double old = it == front.begin() ? 2.0 * engine.area() : std::prev(it)->second.num_ands();
      if (old <= engine.area()) break;
      for (int d = from; d < to; ++d)
        gained += std::log(std::min(2.0, old / std::max(1, engine.area()))) / d;
      if (it == front.end()) break;
    }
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

  // Counts the work of the running episode so far.
  void charge() {
    const auto work = static_cast<double>(engine.clock() - charged);
    spent[depth_served] += work;
    served[depth_served] += work;
    charged = engine.clock();
  }
  // The depth with the least work against its weight, down to one below the front.
  int choose_depth() {
    const int least = front.begin()->first;
    // Some threads may do nothing but look for a new level; the others leave it to them then.
    const bool split = options.settings.below_threads > 0 && least > 1;
    if (split && index < options.settings.below_threads) return least - 1;
    const int most = std::min(options.max_depth, std::prev(front.end())->first);
    int goal = split ? least : std::max(1, least - 1);
    double lowest = 1e300;
    for (int d = goal, last = std::max(goal, most); d <= last; ++d) {
      const double t =
          spent[d] * std::pow(d, options.settings.depth_bias) * (1 + 0.1 * engine.uniform());
      if (t < lowest) {
        lowest = t;
        goal = d;
      }
    }
    return goal;
  }

  // Runs until exchange() returns false.
  template <class Exchange>
  void run(Exchange exchange) {
    const Settings& cfg = options.settings;
    bool going = true;
    const bool interleave = cfg.interleave > 0;
    const bool charge_running = cfg.charge_running > 0 || interleave;
    bool exchanged = false;
    const auto proceed = [&] {
      while (going && engine.clock() >= next) {
        if (charge_running && depth_served) charge();
        going = exchange();
        exchanged = true;
      }
      return going;
    };
    bool first = charge_running;
    while (proceed()) {
      if (front.begin()->second.num_ands() == 0) {  // wires only: nothing to improve
        engine.advance(next - engine.clock());
        continue;
      }
      if (first) {
        // Nothing is known of the others yet: leave the first choices to the threads before.
        const auto before = spent;
        for (int i = 0; i < index; ++i) spent[choose_depth()] += options.epoch_ms * 1e6;
        depth_served = choose_depth();
        if (!interleave) spent = before;
        first = false;
      } else {
        depth_served = choose_depth();
      }
      int goal = depth_served;
      const bool below = goal < front.begin()->first;  // no circuit this shallow is known
      const bool steady = below && cfg.below_threads > 0;  // does not pause
      const auto own = [below](double special, double general) {
        return below && special > 0 ? special : general;
      };
      const double growth = own(cfg.below_growth, cfg.growth);
      const double stride = own(cfg.below_stride, cfg.stride);
      const int samples = static_cast<int>(own(cfg.below_samples, cfg.critical_samples));
      // Start from this depth, or push down a circuit that is a few levels deeper.
      const int far = static_cast<int>(own(cfg.below_reach, cfg.reach));
      const int near = below ? std::min(far, static_cast<int>(cfg.below_near)) : 0;
      charged = engine.clock();
      const auto began = engine.clock();
      gained = 0;
      double exchange_rate = 0;
      int aim = 0, retries = 0, kind = 0, lead = 0;
      const auto waiting = paused.find(goal);
      // An episode for a level that was found since is over.
      const bool stale = waiting != paused.end() && !below && (waiting->second.kind & 1) &&
                         waiting->second.goal == goal;
      if (waiting != paused.end() && !stale &&
          (below || engine.uniform() < cfg.dive_probability)) {
        Paused& p = waiting->second;
        engine.load(p.net);
        goal = p.goal, aim = p.aim, retries = p.retries, kind = p.kind, lead = p.lead;
        exchange_rate = p.exchange_rate;
        paused.erase(waiting);
      } else {
        const bool dive = waiting == paused.end() || stale;
        if (stale) paused.erase(waiting);
        auto from = front.upper_bound(goal + near + engine.pick(far - near + 1));
        if (from != front.begin()) --from;
        const Aig* net = &from->second;
        if (engine.uniform() < own(cfg.below_dive, cfg.dive_probability) && dive) goal = 1;
        if (engine.uniform() < cfg.start_probability)
          net = &shared.starts[engine.pick(static_cast<int>(shared.starts.size()))].second;
        engine.load(*net);
        kind = below + (goal < depth_served ? 8 : 0);
        for (const auto& start : shared.starts)
          if (net == &start.second) kind |= 4;
        lead = std::clamp(engine.depth() - depth_served, 0, 10);
        if (engine.uniform() < cfg.remap_probability) {
          kind |= 2;
          engine.remap(goal);
          record();
        }
        exchange_rate =
            cfg.exchange_low * std::pow(cfg.exchange_high / cfg.exchange_low, engine.uniform());
        aim = engine.depth();
        retries = static_cast<int>(cfg.retries);
      }
      bool pause = false;
      bool ok = true;
      exchanged = false;
      while (engine.depth() > goal && proceed()) {
        if (interleave && exchanged) {
          exchanged = false;
          if (steady) {
            // Another thread was faster: look for the next level.
            const int least = front.begin()->first;
            if (least <= depth_served && engine.depth() > least) {
              ok = false;
              break;
            }
            continue;
          }
          // Go on only while this depth is still the one with the least work.
          if (choose_depth() != depth_served) {
            paused.insert_or_assign(
                depth_served, Paused{engine.save(), goal, aim, retries, kind, lead, exchange_rate});
            pause = true;
            break;
          }
        }
        const int depth = engine.depth();
        if (depth <= aim) aim = depth - 1 - static_cast<int>(stride * depth * engine.uniform());
        const bool stuck = !engine.deepen(std::max(goal, aim), exchange_rate, samples);
        if (stuck && retries-- > 0) {
          // Change the structure and go on from there.
          if (cfg.retry_moves >= 1)
            engine.shake(1 + engine.pick(static_cast<int>(cfg.retry_moves)), cfg.retry_focus);
          const int spare = cfg.retry_tight > 0 ? 1 : 0;
          for (int i = static_cast<int>(cfg.retry_walk); i > 0; --i)
            engine.shrink(engine.depth() - spare, engine.pick(static_cast<int>(cfg.uphill) + 1),
                          cfg.retry_focus);
          if (engine.depth() < depth) record();
          continue;
        }
        if (stuck || engine.area() > growth * std::max(1, area_near(depth - 1))) {
          ok = false;
          break;
        }
        for (int i = static_cast<int>(cfg.cleanup); i > 0; --i)
          engine.shrink(std::max(goal, aim), 0);
        if (engine.depth() < depth) record();
      }
      if (ok && going && !pause) {
        int low = engine.area();
        for (int dry = 0; dry < static_cast<int>(cfg.patience) && proceed();) {
          const auto uphill = static_cast<int>(cfg.uphill);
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
      charge();
      auto& y = yields[{kind, lead}];
      y[0] += !pause, y[1] += gained > 0, y[2] += 1e-9 * static_cast<double>(engine.clock() - began);
      y[3] += gained;
      depth_served = 0;
    }
  }
};

}  // namespace

Front search(const std::vector<Aig>& starts, const Options& options, Report* report) {
  if (starts.empty()) throw std::invalid_argument("no starting circuit");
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
  {
    Engine e(options.seed, starts[0], options.settings);
    for (const Aig& net : starts) {
      e.load(net);
      if (!e.correct()) throw std::invalid_argument("starting circuits differ in function");
      shared.starts.emplace_back(e.depth(), e.save());
      add(shared.front, e.depth(), shared.starts.back().second);
    }
  }
  std::vector<std::optional<Worker>> workers(static_cast<std::size_t>(options.threads));
  shared.running.resize(workers.size());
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
        shared.running[static_cast<std::size_t>(w->index)] = w->depth_served;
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
      w->run(exchange);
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
    for (const auto& w : workers) {
      report->threads.push_back(w->engine.counts());
      for (const auto& [key, y] : w->yields)
        for (std::size_t i = 0; i < 4; ++i) report->yields[key][i] += y[i];
    }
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
