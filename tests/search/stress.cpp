// Long random test of the CPU search, run by hand: search_stress CASES [FIRST_SEED [THREADS]].
// Every case searches a random circuit with random settings, also those that are off by default,
// twice. For a case that goes wrong, prints the command that repeats it and its settings. THREADS
// is the most that a case may use. Build it with -fsanitize=address,undefined or -fsanitize=thread
// to look for errors in memory use and in what the threads share.
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "reference.hpp"
#include "search/engine.hpp"
#include "search/search.hpp"

namespace {

using namespace aig;

struct Maker {
  std::mt19937_64 rng;
  Aig net;
  int pick(int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); }
  Lit both(Lit a, Lit b) { return net.add_and(std::min(a, b), std::max(a, b)); }
  Lit either(Lit a, Lit b) { return lit_not(both(lit_not(a), lit_not(b))); }
  Lit differ(Lit a, Lit b) {
    const Lit one = either(a, b), two = both(a, b);
    return both(one, lit_not(two));
  }
  Lit any(NodeId from) {
    const auto k = from + static_cast<NodeId>(rng() % (net.num_nodes() - from));
    return make_lit(k, rng() & 1);
  }

  void loose() {  // random gates, mostly over recent ones
    net = Aig::with_inputs(static_cast<std::uint32_t>(1 + pick(14)));
    for (int n = pick(250); n > 0; --n) {
      const Lit a = any(pick(3) && net.num_nodes() > 12 ? net.num_nodes() - 12 : 0), b = any(0);
      both(a, b);
    }
    for (int n = 1 + pick(8); n > 0; --n) net.add_po(any(0));
  }
  void product() {
    const auto n = static_cast<std::uint32_t>(2 + pick(4));
    net = Aig::with_inputs(2 * n);
    std::vector<Lit> sum(2 * n, kLitFalse);
    for (std::uint32_t i = 0; i < n; ++i) {
      Lit carry = kLitFalse;
      for (std::uint32_t j = 0; j < n; ++j) {
        const Lit p = both(net.pi_lit(i), net.pi_lit(n + j)), q = sum[i + j], x = differ(p, q);
        sum[i + j] = differ(x, carry);
        const Lit one = both(p, q), two = both(x, carry);
        carry = either(one, two);
      }
      sum[i + n] = carry;
    }
    for (Lit x : sum) net.add_po(x);
  }
  void count() {
    net = Aig::with_inputs(static_cast<std::uint32_t>(4 + pick(10)));
    std::vector<Lit> sum(4, kLitFalse);
    for (std::uint32_t i = 0; i < net.num_pis; ++i) {
      Lit carry = net.pi_lit(i);
      for (Lit& bit : sum) {
        const Lit next = both(bit, carry);
        bit = differ(bit, carry);
        carry = next;
      }
    }
    for (Lit x : sum) net.add_po(x);
  }
  Lit table(std::uint32_t inputs) {
    if (inputs == 0) return rng() & 1;
    const Lit s = net.pi_lit(inputs - 1), a = table(inputs - 1), b = table(inputs - 1);
    const Lit p = both(s, a), q = both(lit_not(s), b);
    return either(p, q);
  }
  void random_functions() {
    net = Aig::with_inputs(static_cast<std::uint32_t>(3 + pick(6)));
    for (int n = 1 + pick(3); n > 0; --n) net.add_po(table(net.num_pis));
  }
  void deep() {  // more than 64 levels that no pass can remove
    net = Aig::with_inputs(static_cast<std::uint32_t>(6 + pick(6)));
    Lit x = net.pi_lit(0);
    for (std::uint32_t i = 0; i < 90; ++i) {
      const Lit y = net.pi_lit(i % net.num_pis);
      x = i % 3 ? both(x, y ^ (i >> 2 & 1)) : differ(x, y);
      if (i % 9 == 0) net.add_po(x);
    }
    net.add_po(x);
  }
  void make() {
    switch (pick(6)) {
      case 0: return product();
      case 1: return count();
      case 2: return random_functions();
      case 3: return deep();
      default: return loose();
    }
  }
};

// Sets about half of the settings to random values and describes them.
std::string change(search::Settings& settings, Maker& m) {
  struct Range {
    const char* name;
    double low, high;
    bool whole;
  };
  constexpr Range kRanges[] = {
      {"rebuild", 0, 1, false},        {"rebuild_steps", 1, 5, true},
      {"rebuild_between", 0, 1, false}, {"rebuild_trees", 0, 1, false},
      {"opening", 0, 3, true},         {"opening_dry", 0, 100, true},
      {"ladder", 0, 1, false},         {"ladder_points", 1, 32, true},
      {"ladder_goals", 2, 10, true},   {"ladder_kept", 1, 6, true},
      {"lag", 1, 5, true},             {"polish", 0, 1, false},
      {"pause", 0, 1, true},           {"reach", 0, 8, true},
      {"patience", 0, 100, true},      {"uphill", 0, 6, true},
      {"divisors", 0, 80, true},       {"cut_leaves", 3, 16, true},
      {"cubes", 0, 80, true},          {"cut_checks", 0, 20, true},
      {"checks", 0, 20, true},         {"enough", 0, 40, true},
      {"remap_leaves", 2, 6, true},    {"remap_cuts", 1, 20, true},
      {"balance_leaves", 0, 40, true}, {"expand_levels", 0, 20, true},
      {"retries", 0, 5, true},         {"retry_moves", 0, 6, true},
      {"critical_samples", 0, 8, true}, {"depth_memory", 0, 8, true},
      {"sample_grow", 0, 1, false},    {"sample_shrink", 0, 0.5, false}};
  std::string text;
  for (const Range& r : kRanges) {
    if (m.pick(2)) continue;
    const double x = r.whole ? r.low + m.pick(static_cast<int>(r.high - r.low) + 1)
                             : r.low + (r.high - r.low) * m.pick(11) / 10;
    settings.set(r.name, x);
    text += std::string(" --set ") + r.name + "=" + std::to_string(x);
  }
  return text;
}

}  // namespace

int main(int argc, char** argv) {
  std::uint64_t cases = 0, from = 1;
  int threads = 4;
  const auto read = [&](int i, auto& to) {
    if (i >= argc) return true;
    const char* const end = argv[i] + std::strlen(argv[i]);
    const auto [stop, error] = std::from_chars(argv[i], end, to);
    return error == std::errc{} && stop == end;
  };
  if (argc < 2 || argc > 4 || !read(1, cases) || !read(2, from) || !read(3, threads) ||
      threads < 1) {
    std::fprintf(stderr, "usage: search_stress CASES [FIRST_SEED [THREADS]]\n");
    return 2;
  }
  std::uint64_t bad = 0, circuits = 0;
  for (std::uint64_t n = 0; n < cases; ++n) {
    const std::uint64_t seed = from + n;
    Maker m{std::mt19937_64(seed), {}};
    m.make();
    if (m.pick(3) == 0)  // repeated, complemented and constant outputs
      for (Lit x : {m.net.pos[0], lit_not(m.net.pos[0]), kLitFalse, kLitTrue}) m.net.add_po(x);
    const Aig golden = m.net;
    search::Options options;
    options.seed = seed;
    options.threads = 1 + m.pick(threads);
    options.epochs = static_cast<std::uint64_t>(1 + m.pick(6));
    options.epoch_ms = 1 + m.pick(20);
    if (m.pick(4) == 0) options.max_depth = m.pick(20);
    const std::string settings = change(options.settings, m);
    const auto check = [&](bool ok, const char* what) {
      if (ok) return;
      ++bad;
      std::printf("search_stress 1 %llu %d: %s; inputs %u, threads %d%s\n",
                  static_cast<unsigned long long>(seed), threads, what, golden.num_pis,
                  options.threads, settings.c_str());
      std::fflush(stdout);
    };
    try {
      search::Report report;
      const search::Front front = search::search({golden}, options, &report);
      check(front == search::search({golden}, options), "another result for the same seed");
      check(report.epochs == options.epochs, "wrong number of epochs");
      check(report.rejected_passes == 0, "a pass changed the function");
      std::uint32_t last = ~0u;
      bool start = false;
      for (const auto& [level, net] : front) {
        ++circuits;
        check(reference::same_function(net, golden), "wrong function");
        check(static_cast<int>(depth(net)) == level, "filed under a wrong depth");
        check(reference::used_gates(net) == net.num_ands(), "gates without users");
        check(net.num_ands() < last, "larger than a shallower circuit");
        last = net.num_ands();
        start |= level <= static_cast<int>(depth(golden)) &&
                 net.num_ands() <= reference::used_gates(golden);
      }
      check(start, "worse than the start");
    } catch (const std::exception& e) {
      check(false, e.what());
    }
  }
  std::printf("%llu cases, %llu circuits, %llu problems\n",
              static_cast<unsigned long long>(cases), static_cast<unsigned long long>(circuits),
              static_cast<unsigned long long>(bad));
  return bad != 0;
}
