#include <dlfcn.h>
#include <unistd.h>

#include <aig/flow.hpp>
#include <charconv>
#include <format>

#include "aig/canon.hpp"
#include "cpu/balance.hpp"
#include "cpu/mapper.hpp"
#include "cpu/rewriter.hpp"
#include "cpu/sweep.hpp"
#include "internal.hpp"
#include "parallel.hpp"
#include "proof.hpp"
#include "gpu.hpp"
#include "search/workspace.hpp"

using namespace aig;
struct aig_circuit {
  Aig net;
};
struct aig_worker {
  std::optional<search::Workspace> ws;
  std::mt19937_64 rng;
  cpu::Team team;
  unsigned step_index = 0;
  cpu::Mapper mapper;
  cpu::Rewriter rewriter;
  uint64_t work = 0;
  aig_worker(const Aig& ref, uint64_t seed, unsigned cores) : rng(seed), team(cores) {
    if (ref.num_pis <= cpu::kMaxInputs) ws.emplace(ref, seed);
  }
  search::Workspace& workspace() {
    if (!ws) throw std::invalid_argument("gate edits require at most 20 inputs");
    return *ws;
  }
};

namespace aig::run {
namespace {
using commands::Cpu;
using commands::View;
struct Step {
  View name;
  Cpu cpu;
  std::map<View, View> flags;
  bool has(View k) const { return flags.contains(k); }
  template <class T>
  T number(View k, T fallback, double lo, double hi) const {
    if (!has(k)) return fallback;
    auto v = flags.at(k);
    T n{};
    auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
    if (ec != std::errc{} || end != v.data() + v.size() || !(n >= lo && n <= hi))
      throw std::invalid_argument(std::format("{}: invalid {} value '{}'", name, k, v));
    return n;
  }
};

Circuit resyn2rs(Worker& w, const Circuit& c) {
  auto a = w.run(c, "balance");
  auto b = w.run(a, "resub -K 6 -N 2 -F 2");
  auto d = w.run(b, "rewrite");
  int f = a.ands() - b.ands() > b.ands() - d.ands() ? 3 : 2;
  return w.run(d, text("refactor; balance; resub -K 8 -N 2 -F %d; rewrite -z; "
                       "resub -K 10 -N 2 -F %d; balance; refactor -z; resub -K 12 -N 2 -F %d; "
                       "rewrite -z; balance",
                       f, f, f));
}

Aig step(aig_worker& w, Aig g, const Step& s, unsigned& used) {
  if (s.cpu == Cpu::balance) return cpu::balance(g, w.rng, w.work);
  if (s.cpu == Cpu::fraig && g.num_pis > cpu::kMaxInputs)
    throw std::invalid_argument("CPU fraig requires at most 20 inputs");
  if (s.cpu == Cpu::fraig) return cpu::sweep(g, w.work);
  if (s.cpu == Cpu::restructure) {
    cpu::Mapper::Options o;
    o.leaves = s.number("-K", 6, 3, 6);
    o.cuts = s.number("-C", 8, 1, 64);
    o.noise = s.number("--noise", 0., 0, 10);
    o.flow_passes = s.number("--flow", 1, 0, 8);
    o.exact_passes = s.number("--exact", 2, 0, 8);
    o.trees = s.has("--trees");
    const int current = static_cast<int>(depth(g));
    int goal = s.has("--area") ? current : 0;
    if (s.has("--goal")) {
      if (s.has("--area")) throw std::invalid_argument("choose --goal or --area");
      auto v = s.flags.at("--goal");
      if (v == "none") {
        goal = 1000000;
      } else {
        const bool relative = v.starts_with('+') || v.starts_with('-');
        const bool negative = v.starts_with('-');
        if (relative) v.remove_prefix(1);
        unsigned n = 0;
        auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
        if (ec != std::errc{} || end != v.data() + v.size() || n > 1000000)
          throw std::invalid_argument("invalid --goal");
        goal = relative ? std::max(0, current + (negative ? -int(n) : int(n))) : int(n);
      }
    }
    const int bound = s.number("--max-depth", std::max(goal, current), current, 1000000);
    cpu::Mapper::Parallel plan{w.team, parallel::map_width, parallel::map_work, parallel::map_chunk};
    auto next = w.mapper.run(g, std::min(bound, goal), o, w.rng, w.work, &plan);
    if (plan.used) used = w.team.size();
    if (depth(next) > static_cast<unsigned>(bound)) return g;
    return next;
  }
  int limit = s.number("--max-depth", 0, 0, 1000000);
  if (s.has("--max-depth") && static_cast<unsigned>(limit) < depth(g))
    throw std::invalid_argument("--max-depth is below the current depth");
  bool zero = s.has("-z") || s.has("--zero-gain");
  if (s.cpu == Cpu::resub)
    return resub(std::move(g), limit,
                 {s.number("-K", 8u, 4, 12), s.number("-N", 1u, 0, 2), zero, s.has("-l"),
                  s.number("-F", 0u, 0, 9)}, &w.team, &used);
  cpu::Rewriter::Options o;
  o.least = zero ? 0 : 1;
  o.cuts = s.number("-C", 8, 1, 64);
  if (s.cpu == Cpu::refactor)
    o.leaves = s.number("-N", 10, 5, 12);
  else if (s.cpu != Cpu::rewrite)
    throw std::invalid_argument("no CPU implementation");
  return w.rewriter.run(g, limit, o, w.rng, w.work);
}

// Child-local only. Parallel search invokes the publisher under the exchange lock.
const std::vector<Aig>* inputs;
const Options* options;
Clock::time_point started;
unsigned epochs;
bool running() {
  return (!options->epochs || epochs < options->epochs) &&
         std::chrono::duration<double>(Clock::now() - started).count() < options->seconds &&
         (!options->cpu || double(std::clock()) / CLOCKS_PER_SEC < options->cpu);
}
void send(const void* ptr, size_t bytes) {
  auto p = static_cast<const char*>(ptr);
  while (bytes) {
    auto n = write(channel, p, bytes);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) throw std::runtime_error("cannot send result");
    p += n;
    bytes -= n;
  }
}
void header(Header h) { send(&h, sizeof h); }
void send_candidate(const Aig& g) {
  header({candidate, g.num_pis, g.num_ands(), g.num_pos()});
  for (auto* v : {&g.fanin0, &g.fanin1})
    send(v->data() + g.first_and(), g.num_ands() * sizeof(Lit));
  send(g.pos.data(), g.pos.size() * sizeof(Lit));
}
thread_local char error[1024];
template <class F>
auto guard(F fn) noexcept -> decltype(fn()) {
  try {
    return fn();
  } catch (const std::exception& e) {
    snprintf(error, sizeof error, "%s", e.what());

  } catch (...) {
    snprintf(error, sizeof error, "flow API error");
  }
  return {};
}
aig_circuit* run_steps(aig_worker* w, const aig_circuit* c, const char* cmd) {
  if (options->gpu) {
    try {
      return new aig_circuit{on_gpu(c->net, cmd)};
    } catch (const std::exception& e) {
      // A GPU failure is terminal even if a plugin would catch an SDK error.
      dprintf(2, "aig run: %s\n", e.what());
      _exit(1);
    }
  }
  std::vector<Step> steps;
  commands::parse(cmd, [&](View name, View key, View value) {
    if (key.empty())
      steps.push_back({name, commands::find(name)->cpu, {}});
    else if (!steps.back().flags.emplace(key, value).second)
      throw std::invalid_argument("duplicate flag");
  });
  auto g = canonicalize(c->net);
  if (!g) throw std::invalid_argument(g.error().message);
  const bool direct = options->commands == cmd;
  unsigned index = 0;
  for (auto& s : steps) {
    // Nested preset calls belong to their outer step. A dynamic C++
    // flow has one summary entry for all of its invocations.
    if (direct) w->step_index = index;
    ++index;
    if (s.cpu == Cpu::resyn2rs) {
      Worker worker = Worker::borrow(w);
      *g = resyn2rs(worker, Circuit(new aig_circuit{std::move(*g)})).get()->net;
    } else {
      unsigned used = 1;
      *g = step(*w, std::move(*g), s, used);
      if (used > 1) header({parallel_step, w->step_index, used, 0});
    }
  }
  return new aig_circuit{std::move(*g)};
}

search::Workspace& gates(aig_worker* w) {
  if (options->gpu) throw std::runtime_error("incremental gate edits require --cpu");
  return w->workspace();
}

const aig_flow_api table = {
    []() -> const char* { return error; },
    [](aig_circuit* c) { delete c; },
    [](const aig_circuit* c) { return int(c->net.num_ands()); },
    [](const aig_circuit* c) { return int(depth(c->net)); },
    [](unsigned n, unsigned m, const unsigned* a, const unsigned* b, unsigned p,
       const unsigned* out) {
      return guard([&] {
        if (n != inputs->front().num_pis || m > options->memory / 16 ||
            p != inputs->front().num_pos())
          throw std::invalid_argument("invalid size");
        Aig g = Aig::with_inputs(n);
        for (unsigned i = 0; i < m; i++) {
          if (lit_id(a[i]) >= g.num_nodes() || lit_id(b[i]) >= g.num_nodes())
            throw std::invalid_argument("invalid gate");
          g.add_and(a[i], b[i]);
        }
        for (unsigned i = 0; i < p; i++) g.add_po(out[i]);
        if (!check_topological(g)) throw std::invalid_argument("invalid output");
        return new aig_circuit{std::move(g)};
      });
    },
    [] { return unsigned(inputs->size()); },
    [](unsigned i) { return guard([&] { return new aig_circuit{inputs->at(i)}; }); },
    [](const aig_circuit* c) {
      return guard([&] {
        auto& g = c->net;
        if (!check_topological(g) || !screen(inputs->front(), g, options->seed))
          throw std::invalid_argument("keep: circuit differs from input");
        if (!running()) throw std::runtime_error("time or epoch limit");
        send_candidate(g);
        return 1;
      });
    },
    [] {
      return guard([] {
        if (!options->epochs || !running()) throw std::runtime_error("time or epoch limit");
        header({commit, 0, 0, 0});
        ++epochs;
        return 1;
      });
    },
    running,
    [](uint64_t seed) { return guard([&] { return new aig_worker(inputs->front(), seed, options->cores); }); },
    [](aig_worker* w) { delete w; },
    [](aig_worker* w, const aig_circuit* c, const char* cmd) {
      return guard([&] { return run_steps(w, c, cmd); });
    },
    [](aig_worker* w, const aig_circuit* c) {
      return guard([&] {
        gates(w).load(c->net);
        return 1;
      });
    },
    [](aig_worker* w) { return guard([&] { return new aig_circuit{gates(w).save()}; }); },
    [](aig_worker* w, int d, int slack) {
      return guard([&] { return 1 + gates(w).shrink(d, 1, slack); });
    },
    [](aig_worker* w, int d, double x) { return guard([&] { return 1 + gates(w).deepen(d, 1, x); }); },
    [](aig_worker* w, int n) {
      return guard([&] {
        gates(w).shake(n);
        return 1;
      });
    }};
}  // namespace

int execute(const Options& o, const std::vector<Aig>& starts) {
  inputs = &starts;
  options = &o;
  started = Clock::now();
  // Built-ins called by a plugin use the host SDK, not the plugin inline variable.
  api = &table;
  if (o.searching()) {
    // Reuse the parallel scheduler. Publish only changed points and an
    // exchange marker, not a second copy of every depth on every exchange.
    auto opts = o.search;
    // Timed points have passed the engine's full verification. Send now;
    // the supervisor rechecks each complete frame against the original.
    opts.improvement = send_candidate;
    opts.publish = [](const search::Front& old, const search::Front* next) {
      if (next)
        for (auto& [d, g] : *next) {
          auto it = old.find(d);
          if (it != old.end() && it->second.num_ands() <= g.num_ands()) continue;
          aig_circuit c{g};
          checked_flow(table.keep(&c));
        }
      header({commit, 0, 0, 0});
    };
    search::search(starts, opts);
    return 0;
  }
  if (!o.source.empty()) {
    auto lib = dlopen(o.library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) throw std::runtime_error(dlerror());
    auto version = reinterpret_cast<const char* (*)()>(dlsym(lib, "aig_flow_version"));
    auto main = reinterpret_cast<int (*)(const aig_flow_api*, uint64_t, unsigned)>(
        dlsym(lib, "aig_flow_main"));
    if (!version || !main || View(version()) != AIG_FLOW_ABI)
      throw std::runtime_error("missing AIG_FLOW or incompatible SDK");
    return main(&table, o.seed, o.epochs);
  }
  Flow flow{o.seed, o.epochs};
  auto w = flow.worker(o.seed);
  do {
    for (auto& c : flow.starts()) flow.keep(w.run(c, o.commands));
    if (o.epochs) flow.epoch();
  } while (epochs < o.epochs);
  return 0;
}
}  // namespace aig::run
