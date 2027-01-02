#include "search/search.hpp"
#include "search/memory.hpp"

#include "aig/aiger.hpp"

#include "cpu/balance.hpp"
#include "cpu/blend.hpp"
#include "cpu/mapper.hpp"
#include "cpu/rewriter.hpp"
#include "cpu/sweep.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

namespace aig::search {
namespace {

double process_cpu() {
  timespec t{};
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
  return static_cast<double>(t.tv_sec) + 1e-9 * static_cast<double>(t.tv_nsec);
}

// Diagnostic (swear01/aig-lab#192).
double thread_cpu() {
  timespec t{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return static_cast<double>(t.tv_sec) + 1e-9 * static_cast<double>(t.tv_nsec);
}
std::uint64_t digest(const Aig& net) {
  std::uint64_t h = net.num_pis;
  const auto mix = [&](std::uint64_t x) { h = (h ^ x) * 0x9e3779b97f4a7c15ull, h ^= h >> 29; };
  for (NodeId k = net.num_pis + 1; k < net.num_nodes(); ++k) mix(net.fanin0[k]), mix(net.fanin1[k]);
  for (const Lit x : net.pos) mix(x);
  return h;
}

// What a thread found and spent in one epoch.
struct Batch {
  std::vector<std::pair<int, Aig>> found;
  std::map<int, double> served;  // estimated work per depth
};

// The threads work through epochs of equal estimated work. In epoch e a thread knows what the
// others did up to epoch e - lag, no matter how far they are, so that timing changes nothing.
class Shared {
 public:
  decltype(Options::publish) publish;
  Starts starts;
  std::shared_ptr<const std::vector<Word>> functions;  // tables of the outputs
  Front front;                                         // of the starts and the counted epochs
  std::uint64_t epochs = 0;                            // that count
  std::exception_ptr error;

  // over() tells whether a time limit has passed.
  Shared(int threads, std::uint64_t lag, std::uint64_t most, std::function<bool()> over)
      : lag_(lag), most_(most), over_(std::move(over)), rows_(static_cast<std::size_t>(threads)) {}

  // Ends `count` epochs of a thread, with all that it did in the first of them.
  void complete(std::size_t index, Batch batch, std::uint64_t count) {
    const std::lock_guard lock(mutex_);
    Row& row = rows_[index];
    row.batches.push_back(std::make_shared<const Batch>(std::move(batch)));
    for (std::uint64_t i = 1; i < count; ++i) row.batches.push_back(nullptr);
    row.done += count;
    const std::uint64_t all = least(&Row::done);
    // Work that ended after a limit does not count.
    if (all > epochs && !stop_ && over_()) stop_ = true;
    for (; epochs < all && !stop_; ++epochs) {
      // Publish an entire exchange or none of it, even if copying a circuit throws.
      // Most epochs have no finds: avoid copying the front on those.
      std::optional<Front> next;
      for (Row& x : rows_)
        if (const auto& b = x.batches[epochs - x.dropped]; b && !b->found.empty()) {
          if (!next) next.emplace(front);
          for (const auto& [depth, net] : b->found) add_verified(*next, depth, net);
        }
      if (publish) publish(front, next ? &*next : nullptr);
      if (next) front.swap(*next);
      stop_ = most_ && epochs + 1 >= most_;
    }
    changed_.notify_all();
  }
  // Waits for what the next epoch of a thread may know, and returns the part that is new to it.
  // Nothing if the search is over.
  std::optional<std::vector<std::shared_ptr<const Batch>>> news(std::size_t index) {
    std::unique_lock lock(mutex_);
    Row& own = rows_[index];
    const std::uint64_t need = own.done >= lag_ ? own.done - lag_ + 1 : 0;
    changed_.wait(lock, [&] {
      return stop_ || (least(&Row::done) >= need && !(most_ && own.done >= most_));
    });
    if (stop_) return std::nullopt;
    std::vector<std::shared_ptr<const Batch>> result;
    for (; own.seen < need; ++own.seen)
      for (const Row& x : rows_)
        if (const auto& b = x.batches[own.seen - x.dropped]; b && &x != &own) result.push_back(b);
    for (const std::uint64_t known = std::min(epochs, least(&Row::seen)); Row& x : rows_)
      for (; x.dropped < known; ++x.dropped) x.batches.pop_front();
    return result;
  }
  // Diagnostic (swear01/aig-lab#192): CPU seconds per depth of every kind of work, and the start
  // that every circuit comes from. The search does not read any of it.
  void note(int kind, int depth, double seconds) {
    const std::lock_guard lock(notes_mutex_);
    notes_[kind][depth] += seconds;
  }
  void descend(const Aig& net, int origin) {
    const auto h = digest(net);
    const std::lock_guard lock(notes_mutex_);
    origins_.emplace(h, origin);
  }
  int origin(const Aig& net) {
    const auto h = digest(net);
    const std::lock_guard lock(notes_mutex_);
    const auto it = origins_.find(h);
    return it == origins_.end() ? -1 : it->second;
  }
  void print(double cpu) {
    std::string text = "{\"cpu\":" + std::to_string(cpu) + ",\"front\":[";
    for (const auto& [depth, net] : front)
      text += (text.back() == '[' ? "[" : ",[") + std::to_string(depth) + "," +
              std::to_string(net.num_ands()) + "," + std::to_string(origin(net)) + "]";
    text += "],\"work\":{";
    const std::lock_guard lock(notes_mutex_);
    constexpr const char* kNames[] = {"opening", "pick", "rebuild", "polish", "dive"};
    for (int kind = 0; kind < 5; ++kind) {
      text += (kind ? ",\"" : "\"") + std::string(kNames[kind]) + "\":{";
      for (const auto& [depth, work] : notes_[kind])
        text += (text.back() == '{' ? "\"" : ",\"") + std::to_string(depth) +
                "\":" + std::to_string(work);
      text += "}";
    }
    std::fprintf(stderr, "record %s}}\n", text.c_str());
  }
  void fail(std::exception_ptr e) {
    const std::lock_guard lock(mutex_);
    if (!error) error = std::move(e);
    stop_ = true;
    changed_.notify_all();
  }

 private:
  struct Row {
    std::deque<std::shared_ptr<const Batch>> batches;  // from epoch `dropped` on
    std::uint64_t dropped = 0, done = 0, seen = 0;     // epochs
  };
  std::uint64_t least(std::uint64_t Row::*count) const {
    std::uint64_t n = ~std::uint64_t{0};
    for (const Row& x : rows_) n = std::min(n, x.*count);
    return n;
  }
  std::uint64_t lag_, most_;
  std::function<bool()> over_;
  std::vector<Row> rows_;
  bool stop_ = false;
  std::map<int, double> notes_[5];
  std::map<std::uint64_t, int> origins_;
  std::mutex notes_mutex_;
  std::mutex mutex_;
  std::condition_variable changed_;
};

// Diagnostic: the CPU time of this thread until the end of the scope, as work of the opening.
struct Timed {
  Shared& shared;
  int depth;
  double began = thread_cpu();
  ~Timed() { shared.note(0, depth, thread_cpu() - began); }
};

struct Worker {
  const Options& options;
  Shared& shared;
  Engine engine;
  std::size_t index;
  Front front;                   // of the starts, all own finds and those of the others so far
  std::map<int, double> spent;   // estimated work per depth, likewise
  Batch batch;                   // of this epoch
  std::uint64_t epoch, next;     // work per epoch, and the clock at the end of this one
  // Passes over whole circuits.
  cpu::Mapper mapper;
  cpu::Rewriter rewriter;
  std::mt19937_64 rng;
  std::map<int, double> rebuilt;  // own work of them per starting depth
  std::uint64_t rejected = 0;
  double rebuild_work = 0;
  // Episodes of area steps only: own work per depth, and the size that the last one left.
  std::map<int, std::pair<double, std::uint32_t>> polished;
  double polish_work = 0;
  int origin = -1;  // diagnostic: the start that the circuit in work comes from

  Worker(const Options& o, Shared& s, int i)
      : options(o),
        shared(s),
        engine(o.seed * 1000003 + static_cast<std::uint64_t>(i), s.starts[0].second.num_pis,
               s.functions, o.settings),
        index(static_cast<std::size_t>(i)),
        front(s.front),
        epoch(std::max<std::uint64_t>(1, static_cast<std::uint64_t>(o.epoch_ms * 1e6))),
        next(engine.clock() + epoch),
        rng(o.seed * 7919 + static_cast<std::uint64_t>(i)) {}

  // Ends the epochs up to the clock and learns what the others found. Of equally small circuits
  // the own one stays, so that the threads remain different. Returns false after the last epoch.
  bool exchange() {
    const std::uint64_t count = (engine.clock() - next) / epoch + 1;
    next += count * epoch;
    shared.complete(index, std::exchange(batch, {}), count);
    const auto news = shared.news(index);
    if (!news) return false;
    for (const auto& b : *news) {
      for (const auto& [depth, net] : b->found) add_verified(front, depth, net);
      for (const auto& [depth, work] : b->served) spent[depth] += work;
    }
    return true;
  }
  void record() {
    const int depth = engine.depth();
    const auto after = front.upper_bound(depth);
    if (after != front.begin() &&
        static_cast<int>(std::prev(after)->second.num_ands()) <= engine.area())
      return;
    if (!engine.correct()) throw std::logic_error("rewriting changed the function");
    // A step can leave equal gates.
    const Aig saved = engine.save();
    std::uint64_t work = 0;
    Aig net = cpu::sweep(saved, work);
    if (net.num_ands() < saved.num_ands() && !cpu::computes(net, *shared.functions, work)) {
      warn_invalid();
      net = saved;
    }
    engine.advance(work);
    add(net);
  }
  // Adds a verified circuit to the front and tells the others.
  void add(const Aig& net) {
    const int depth = static_cast<int>(aig::depth(net));
    add_verified(front, depth, net);
    shared.descend(net, origin);
    batch.found.emplace_back(depth, net);
  }
  void warn_invalid() {
    std::fprintf(stderr, "warning: worker %zu discarded invalid pass (total %llu)\n", index,
                 static_cast<unsigned long long>(++rejected));
  }
  // Replaces the own circuit of this depth by an equally large one, to go on from there later.
  void drift() {
    const auto own = front.find(engine.depth());
    if (own != front.end() && static_cast<int>(own->second.num_ands()) == engine.area()) {
      if (!engine.correct()) throw std::logic_error("rewriting changed the function");
      own->second = engine.save();
      shared.descend(own->second, origin);
    }
  }
  // Smallest known area at this depth, or that of the shallowest circuit.
  int area_near(int depth) const {
    auto it = front.upper_bound(depth);
    if (it != front.begin()) --it;
    return static_cast<int>(it->second.num_ands());
  }

  // Up to `most` circuits of the front, chosen one by one so that together they come closest to it:
  // the least sum over the depths of ln(area / area of the front) / depth, where a depth that no
  // chosen circuit reaches, or reaches with more than twice the area, counts as twice the area.
  // Only shallow circuits would leave the depths where the area drops without an opening.
  std::vector<Aig> covering(std::size_t most) const {
    const int last = std::prev(front.end())->first;
    std::vector<double> lag(static_cast<std::size_t>(last) + 1, std::log(2.0));
    std::vector<Aig> chosen;
    while (chosen.size() < most) {
      const auto after = [&](const Aig& net, int depth, int at) {
        const double old = lag[static_cast<std::size_t>(at)];
        if (at < depth) return old;
        const double floor = std::max(1U, static_cast<unsigned>(std::prev(front.upper_bound(at))->second.num_ands()));
        return std::min(old, std::log(std::max(1.0, net.num_ands() / floor)));
      };
      auto best = front.end();
      double most_gain = 0;
      for (auto it = front.begin(); it != front.end(); ++it) {
        double gain = 0;
        for (int at = std::max(1, it->first); at <= last; ++at)
          gain += (lag[static_cast<std::size_t>(at)] - after(it->second, it->first, at)) / at;
        if (gain > most_gain) most_gain = gain, best = it;
      }
      if (best == front.end()) break;
      for (int at = std::max(1, best->first); at <= last; ++at)
        lag[static_cast<std::size_t>(at)] = after(best->second, best->first, at);
      chosen.push_back(best->second);
    }
    return chosen;
  }

  double uniform() { return static_cast<double>(rng() >> 11) * 0x1p-53; }
  int pick(int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); }
  // Maybe maps the circuit anew, then merges equal gates and rewrites it.
  Aig pass(const Aig& net, std::uint64_t& work) {
    const int depth = static_cast<int>(aig::depth(net));
    Aig result = net;
    if (pick(4)) {
      cpu::Mapper::Options o;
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
    result = cpu::sweep(result, work);
    const int rounds = 1 + pick(4), least = pick(4) ? 0 : 1;
    for (int i = 0; i < rounds; ++i) {
      cpu::Rewriter::Options o;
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
    cpu::Mapper::Options o;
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
    mapper.run(net, goals, static_cast<int>(cfg.ladder_points), o, rng, work, [&](Aig x) {
      x = cpu::sweep(x, work);
      const double r = ratio(x);
      if (std::none_of(results.begin(), results.end(), [&](const Result& y) {
            return y.net.num_ands() == x.num_ands() && aig::depth(y.net) == aig::depth(x);
          }))
        results.push_back({r, std::move(x)});
      return true;
    });
    const auto better = [](const Result& x, const Result& y) { return x.ratio < y.ratio; };
    std::stable_sort(results.begin(), results.end(), better);
    if (results.size() > static_cast<std::size_t>(cfg.ladder_kept))
      results.erase(results.begin() + static_cast<std::ptrdiff_t>(cfg.ladder_kept), results.end());
    const int rounds = 1 + pick(4), least = pick(4) ? 0 : 1;
    for (Result& x : results) {
      for (int i = 0; i < rounds; ++i) {
        cpu::Rewriter::Options r;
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
  // Passes over whole circuits, cheap ones first, so that a short search has the results of a
  // fixed flow early: maps a start for several depths and rewrites the results as long as they
  // shrink, then does the same once more from what that left. The threads share the starts. If
  // there are more threads than starts, those of one start differ in what they do first.
  template <class Proceed>
  void open(Proceed proceed) {
    const Settings& cfg = options.settings;
    std::vector<Aig> nets = covering(static_cast<std::size_t>(cfg.opening));
    struct Track {
      Aig net;
      double gain;  // share of the gates that the last round saved, or a guess
      int rounds = 0, misses = 0;
      int origin = -1;
    };
    constexpr double kGuess = 0.1;
    std::vector<Track> tracks;
    const auto spend = [&](std::uint64_t& work) {
      engine.advance(work);
      work = 0;
      return proceed();
    };
    const auto ratio = [&](const Aig& x) {
      return static_cast<double>(x.num_ands()) / area_near(static_cast<int>(aig::depth(x)));
    };
    const auto follow = [&](Aig net) {
      const auto depth = aig::depth(net);
      for (Track& t : tracks)
        if (aig::depth(t.net) == depth) {
          if (net.num_ands() < t.net.num_ands()) t = {std::move(net), kGuess, 0, 0, origin};
          return;
        }
      tracks.push_back({std::move(net), kGuess, 0, 0, origin});
    };
    // Zero-gain replacements change the structure, which lets later rounds save more. Once they
    // save little, a round also resubstitutes, balances and maps, and then combines the versions.
    const auto round = [&](Track& t, std::uint64_t& work) {
      const auto before = static_cast<double>(t.net.num_ands());
      const int depth = static_cast<int>(aig::depth(t.net));
      const Timed timed{shared, depth};
      origin = t.origin;
      std::vector<Aig> versions;
      const auto rewrite = [&](int leaves) {
        cpu::Rewriter::Options o;
        o.least = 0;
        o.leaves = leaves;
        t.net = rewriter.run(t.net, 0, o, rng, work);
        // Large tables make this slower than the rewriting, so only once per round.
        if (leaves > 4) t.net = cpu::sweep(t.net, work);
        versions.push_back(t.net);
      };
      const bool slow = t.gain < 5 * cfg.opening_least;
      // Resubstitution saves gates that the others miss, but takes longer.
      const auto resubstitute = [&] {
        cpu::Rewriter::Options o;
        o.least = 0;
        o.leaves = 8;
        o.added = 3;
        t.net = rewriter.run(t.net, 0, o, rng, work);
        versions.push_back(t.net);
      };
      const auto steps = [&] {
        rewrite(4);
        if (slow) resubstitute();
        rewrite(8);
        if (slow) resubstitute();
        rewrite(4);
      };
      if (slow) {
        versions.push_back(t.net);
        t.net = cpu::balance(t.net, rng, work);
      }
      steps();
      if (slow) {
        cpu::Mapper::Options o;
        o.trees = pick(3) == 0;
        o.leaves = o.trees ? 6 : 4;
        o.cuts = o.trees ? 12 : 8;
        o.exact_passes = 1;
        o.noise = 0.1;
        mapper.run(t.net, {depth}, static_cast<int>(cfg.ladder_points), o, rng, work, [&](Aig x) {
          t.net = std::move(x);
          return true;
        });
        steps();
        std::stable_sort(versions.begin(), versions.end(), [](const Aig& x, const Aig& y) {
          return x.num_ands() < y.num_ands();
        });
        t.net = cpu::blend(versions, 0, rng, work);
      }
      if (offer(t.net, true) == Offer::invalid) return false;
      t.gain = 1 - t.net.num_ands() / before;
      t.misses = t.gain < cfg.opening_least ? t.misses + 1 : 0;
      ++t.rounds;
      return true;
    };
    double noise = 0;
    const auto map = [&](const Aig& net, int leaves, std::uint64_t& work) {
      const int depth = static_cast<int>(aig::depth(net));
      const Timed timed{shared, depth};
      origin = shared.origin(net);
      cpu::Mapper::Options o;
      o.noise = noise;
      o.leaves = leaves;
      o.cuts = leaves == 4 ? 8 : 16;
      o.exact_passes = 1;
      std::vector<int> goals{1, depth - 2, depth - 1, depth, depth + 2, depth * 5 / 4 + 2};
      for (int tenths = 6; tenths < 10; ++tenths) goals.push_back(depth * tenths / 10);
      for (int& goal : goals) goal = std::max(goal, 1);
      std::sort(goals.begin(), goals.end());
      goals.erase(std::unique(goals.begin(), goals.end()), goals.end());
      bool going = true;
      mapper.run(net, goals, static_cast<int>(cfg.ladder_points), o, rng, work, [&](Aig x) {
        if (offer(x, true) != Offer::invalid) follow(std::move(x));
        return going = spend(work);
      });
      return going;
    };
    // Rounds for the circuit that is about to improve the front the most. One that lags behind it
    // drops out if ten more rounds like the last would not make up for that.
    const auto rounds = [&](int most) {
      std::uint64_t work = 0;
      for (; most > 0; --most) {
        auto next = tracks.end();
        double least = 0;
        for (auto it = tracks.begin(); it != tracks.end(); ++it) {
          const Track& t = *it;
          const double lag = ratio(t.net);
          if (t.misses >= 2 || (t.rounds > 0 && lag * (1 - 10 * t.gain) > 1)) continue;
          if (const double after = lag * (1 - t.gain); next == tracks.end() || after < least) {
            next = it;
            least = after;
          }
        }
        if (next == tracks.end()) return true;
        if (!round(*next, work)) tracks.erase(next);
        if (!spend(work)) return false;
      }
      return true;
    };
    // Gate by gate, which costs less area than a new mapping when few paths are too long. Takes
    // about `limit` of work.
    const auto dive = [&](const Aig& net, std::uint64_t limit) {
      const Timed timed{shared, static_cast<int>(aig::depth(net))};
      origin = shared.origin(net);
      const auto began = engine.clock();
      engine.load(net);
      const int area = engine.area();
      while (engine.clock() - began < limit && engine.area() <= area * 1.1) {
        const int depth = engine.depth();
        if (depth <= 1 || !engine.deepen(depth - 1, cfg.exchange_low)) break;
        if (engine.depth() < depth) record();
        if (!proceed()) return false;
      }
      return true;
    };
    const auto cycle = [&](const std::vector<Aig>& from) {
      std::uint64_t work = 0;
      tracks.clear();
      for (const Aig& net : from) {
        origin = shared.origin(net);
        std::fprintf(stderr, "opened %zu %d %u %d\n", index, static_cast<int>(aig::depth(net)),
                     static_cast<unsigned>(net.num_ands()), origin);
        follow(net);
      }
      for (const Aig& net : from)
        if (!map(net, 4, work) || !rounds(2)) return false;
      for (const Aig& net : from) {
        const auto began = engine.clock();
        if (!map(net, 6, work) || !dive(net, (engine.clock() - began) / 4)) return false;
      }
      // A second mapping of the shallowest result often saves another level.
      return rounds(12) && map(Aig(front.begin()->second), 6, work) && rounds(INT_MAX);
    };
    // The other ways to begin: two mappings for depth in a row, or area first.
    const auto deep = [&](const Aig& net) {
      std::uint64_t work = 0;
      std::fprintf(stderr, "opened %zu %d %u %d\n", index, static_cast<int>(aig::depth(net)),
                   static_cast<unsigned>(net.num_ands()), shared.origin(net));
      return map(net, 6, work) && map(Aig(front.begin()->second), 6, work) && rounds(INT_MAX);
    };
    const auto small = [&](const Aig& net) {
      origin = shared.origin(net);
      follow(net);
      return rounds(INT_MAX);
    };
    const std::size_t role = index / nets.size();
    if (role > 2) noise = 0.15;
    for (std::size_t n = index % nets.size(); n < nets.size();
         n += static_cast<std::size_t>(options.threads)) {
      const Aig& net = nets[n];
      if (!(role % 4 == 1 ? deep(net) : role % 4 == 2 ? small(net) : cycle({net}))) return;
      // Again from the smallest and the shallowest result, or from any two.
      std::vector<Aig> again{std::prev(front.end())->second};
      if (front.size() > 1) again.push_back(front.begin()->second);
      if (role > 0) {
        noise = 0.15;
        for (Aig& x : again)
          x = std::next(front.begin(), pick(static_cast<int>(front.size())))->second;
      }
      if (!cycle(again)) return;
      noise = 0;
    }
    for (const auto& [depth, net] : Front(front)) {
      const auto at = front.find(depth);
      if (at == front.end()) continue;
      const Timed timed{shared, depth};
      origin = shared.origin(at->second);
      engine.load(at->second);
      int low = engine.area();
      for (int dry = 0; dry < static_cast<int>(cfg.opening_dry); ++dry) {
        if (!proceed()) return;
        engine.shrink(depth, 0);
        if (engine.area() < low) {
          low = engine.area();
          dry = 0;
        }
      }
      record();
    }
  }
  // Checks a circuit that a pass left and adds it to the front if it is better.
  enum class Offer { skipped, accepted, invalid };
  Offer offer(const Aig& candidate, bool as_it_is = false) {
    if (!improves(candidate)) return Offer::skipped;
    // The area steps load it when its turn comes.
    std::uint64_t work = 0;
    const Aig net = as_it_is ? candidate : cpu::sweep(candidate, work);
    const bool valid = cpu::computes(net, *shared.functions, work);
    engine.advance(work);
    if (!valid) {
      warn_invalid();
      return Offer::invalid;
    }
    add(net);
    return Offer::accepted;
  }
  bool improves(const Aig& net) const {
    const auto after = front.upper_bound(static_cast<int>(aig::depth(net)));
    return after == front.begin() || std::prev(after)->second.num_ands() > net.num_ands();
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
    origin = shared.origin(net);
    for (int left = static_cast<int>(options.settings.rebuild_steps); left > 0 && proceed();
         --left) {
      const auto began = engine.clock();
      const double cpu = thread_cpu();
      std::uint64_t work = 0;
      const double share = options.settings.ladder;
      net = share > 0 && uniform() < share ? ladder(net, work) : pass(net, work);
      engine.advance(work);
      const Offer outcome = offer(net);
      if (outcome == Offer::accepted) {
        left = static_cast<int>(options.settings.rebuild_steps) + 1;
      }
      const auto spent_now = static_cast<double>(engine.clock() - began);
      rebuild_work += spent_now;
      rebuilt[from] += spent_now;
      shared.note(2, from, thread_cpu() - cpu);
      if (outcome == Offer::invalid) break;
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
    const double cpu = thread_cpu();
    origin = shared.origin(front.at(from));
    engine.load(front.at(from));
    shrink(from, proceed);
    const auto work = static_cast<double>(engine.clock() - began);
    polish_work += work;
    shared.note(3, from, thread_cpu() - cpu);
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

  void run() {
    const Settings& cfg = options.settings;
    bool going = true;
    const auto proceed = [&] {
      while (going && engine.clock() >= next) going = exchange();
      return going;
    };
    if (cfg.opening >= 1 && front.begin()->second.num_ands() > 0) {
      open(proceed);
    }
    while (proceed()) {
      if (front.begin()->second.num_ands() == 0) {  // wires only: nothing to improve
        engine.advance(next - engine.clock());
        continue;
      }
      if (behind()) {
        serve(proceed);
        continue;
      }
      const auto [served_depth, goal, net] =
          aig::search::pick(front, shared.starts, spent, options.max_depth, cfg, engine);
      std::uint64_t began = engine.clock();
      double cpu = thread_cpu();
      int from = origin = shared.origin(net);
      engine.load(net);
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
          const double paused = thread_cpu();
          const Aig held = engine.save();
          while (behind() && proceed()) serve(proceed);
          if (!going) break;
          engine.load(held);
          began += engine.clock() - stopped;
          cpu += thread_cpu() - paused;
          origin = from;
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
      batch.served[served_depth] += work;
      shared.note(goal == 1 ? 4 : 1, served_depth, thread_cpu() - cpu);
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
  check_memory(starts, options.settings, options.threads, options.available_bytes);
  const double cpu_start = process_cpu();
  const auto wall_start = std::chrono::steady_clock::now();
  const auto wall = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
  };

  std::uint64_t rejected_starts = 0;
  constexpr double kShares[] = {0.05, 0.1, 0.2, 0.25, 0.35, 0.5, 0.75, 1};  // of the CPU budget
  std::size_t printed = 0;
  Shared shared(options.threads, static_cast<std::uint64_t>(options.settings.lag), options.epochs,
                [&] {
                  // Diagnostic: the search itself is not changed.
                  while (options.cpu_seconds > 0 && printed < std::size(kShares) &&
                         process_cpu() >= options.cpu_seconds * kShares[printed]) {
                    if (++printed < std::size(kShares)) shared.print(process_cpu());
                  }
                  const auto over = [](double now, double limit) {
                    return limit > 0 && now >= limit;
                  };
                  return over(process_cpu(), options.cpu_seconds) ||
                         over(wall(), options.wall_seconds);
                });
  shared.publish = options.publish;
  {
    if (starts[0].num_pis > kMaxInputs) throw std::invalid_argument("too many inputs");
    shared.functions = std::make_shared<const std::vector<Word>>(cpu::outputs(starts[0]));
    std::uint64_t work = 0;
    for (const Aig& start : starts) {
      if (start.num_pis != starts[0].num_pis || start.num_pos() != starts[0].num_pos())
        throw std::invalid_argument("circuits differ in inputs or outputs");
      Aig net = cpu::sweep(start, work);
      if (!cpu::computes(net, *shared.functions, work)) {
        if (!cpu::computes(start, *shared.functions, work))
          throw std::invalid_argument("starting circuits differ in function");
        net = start;
        std::fprintf(stderr, "warning: discarded invalid initial sweep (total %llu)\n",
                     static_cast<unsigned long long>(++rejected_starts));
      }
      const int depth = static_cast<int>(aig::depth(net));
      add_verified(shared.front, depth, net);
      shared.descend(net, static_cast<int>(shared.starts.size()));
      shared.starts.emplace_back(depth, std::move(net));
    }
  }
  std::vector<std::optional<Worker>> workers;
  {
    std::vector<std::jthread> threads;
    try {
      workers = decltype(workers)(static_cast<std::size_t>(options.threads));
      threads.reserve(workers.size());
      if (report) report->threads.reserve(report->threads.size() + workers.size());
      for (int i = 0; i < options.threads; ++i)
        threads.emplace_back([&, i] {
          try {
            // Memory of an engine is touched first by its own thread.
            workers[static_cast<std::size_t>(i)].emplace(options, shared, i).run();
          } catch (...) {
            shared.fail(std::current_exception());
          }
        });
    } catch (...) {
      // Wake workers waiting for a thread that never started before joining them.
      shared.fail(std::current_exception());
    }
  }
  if (report) {
    report->rejected_passes = rejected_starts;
    for (const auto& w : workers)
      if (w) report->rejected_passes += w->rejected;
  }
  if (shared.error) {
    if (options.partial) *options.partial = std::move(shared.front);
    if (report) report->epochs = shared.epochs;
    std::rethrow_exception(shared.error);
  }
  shared.print(process_cpu());
  if (report) {
    report->epochs = shared.epochs;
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
