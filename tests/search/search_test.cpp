// The CPU search: results are equivalent, respect the front, and repeat for a seed.
#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "search/engine.hpp"
#include "search/search.hpp"

namespace {

using namespace aig;

int failures = 0;
void expect(bool ok, const char* what, int line) {
  if (ok) return;
  std::fprintf(stderr, "line %d: %s\n", line, what);
  ++failures;
}
#define EXPECT(x) expect((x), #x, __LINE__)

Aig random_circuit(std::uint32_t inputs, int gates, int outputs, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  Aig g = Aig::with_inputs(inputs);
  const auto pick = [&](std::uint32_t from) {
    return make_lit(from + static_cast<NodeId>(rng() % (g.num_nodes() - from)), rng() & 1);
  };
  for (int i = 0; i < gates; ++i) {
    // Mostly recent operands, for depth.
    const std::uint32_t from = rng() % 3 && g.num_nodes() > 12 ? g.num_nodes() - 12 : 0;
    const Lit a = pick(from), b = pick(0);
    g.add_and(std::min(a, b), std::max(a, b));
  }
  for (int i = 0; i < outputs; ++i) g.add_po(pick(0));
  return g;
}

// n-bit ripple adder without carry in: XORs, reconvergence and a long path.
Aig adder(std::uint32_t bits) {
  Aig g = Aig::with_inputs(2 * bits);
  const auto conj = [&](Lit a, Lit b) { return g.add_and(std::min(a, b), std::max(a, b)); };
  const auto exclusive = [&](Lit a, Lit b) {
    return conj(lit_not(conj(a, b)), lit_not(conj(lit_not(a), lit_not(b))));
  };
  Lit carry = kLitFalse;
  for (std::uint32_t i = 0; i < bits; ++i) {
    const Lit a = g.pi_lit(i), b = g.pi_lit(bits + i), x = exclusive(a, b);
    g.add_po(exclusive(x, carry));
    carry = lit_not(conj(lit_not(conj(a, b)), lit_not(conj(x, carry))));
  }
  g.add_po(carry);
  return g;
}

void check_front(const search::Front& front, const Aig& golden) {
  EXPECT(!front.empty());
  std::uint32_t last = ~0u;
  for (const auto& [level, net] : front) {
    EXPECT(check_topological(net).has_value());
    EXPECT(search::equivalent(net, golden));
    EXPECT(static_cast<int>(depth(net)) == level);
    EXPECT(net.num_ands() < last);
    last = net.num_ands();
  }
}

void engine_steps() {
  // Every accepted step keeps the function, the depth limit and the area bound.
  for (std::uint32_t inputs : {3u, 6u, 9u, 11u, 13u}) {
    const Aig golden = random_circuit(inputs, 150, 6, inputs);
    search::Engine e(7, golden, {});
    EXPECT(e.correct());
    const int limit = e.depth();
    for (int i = 0; i < 400; ++i) {
      const int area = e.area(), slack = i % 5 == 0 ? 2 : 0;
      const bool taken = e.shrink(limit, slack);
      EXPECT(e.area() <= area + slack);
      EXPECT(taken || e.area() == area);
      EXPECT(e.depth() <= limit);
      if (taken) {
        EXPECT(e.correct());
        const Aig net = e.save();
        EXPECT(static_cast<int>(net.num_ands()) == e.area());
        EXPECT(static_cast<int>(depth(net)) == e.depth());
        EXPECT(search::equivalent(net, golden));
      }
    }
    for (int i = 0; i < 10 && e.deepen(1, 1, 3); ++i) {
      EXPECT(e.correct());
      EXPECT(search::equivalent(e.save(), golden));
    }
  }
}

void remaps() {
  // Rebuilding keeps the function, for every cut size.
  for (std::uint32_t inputs : {1u, 2u, 5u, 8u, 12u})
    for (int leaves : {2, 4, 6}) {
      const Aig golden = random_circuit(inputs, 150, 6, inputs);
      search::Remapper remapper;
      std::mt19937_64 rng(3);
      std::uint64_t work = 0;
      for (int goal : {0, 100}) {
        const Aig net = remapper.run(golden, goal, leaves, 8, rng, work);
        EXPECT(check_topological(net).has_value());
        EXPECT(search::equivalent(net, golden));
      }
      EXPECT(work > 0);
      search::Settings settings;
      settings.remap_leaves = leaves;
      search::Engine e(7, golden, settings);
      e.remap(1);
      EXPECT(e.correct());
      EXPECT(search::equivalent(e.save(), golden));
    }
  // A ripple carry is not the shallowest form, and a circuit without gates stays as it is.
  search::Engine e(7, adder(8), {});
  const int before = e.depth();
  e.remap(1);
  EXPECT(e.depth() < before);
  Aig bare = Aig::with_inputs(2);
  bare.add_po(kLitFalse);
  bare.add_po(lit_not(bare.pi_lit(1)));
  search::Engine none(7, bare, {});
  none.remap(1);
  EXPECT(none.correct() && none.area() == 0);
}

void shakes() {
  // Rebuilding gates at any cost keeps the function, and the engine works on afterwards.
  for (std::uint32_t inputs : {1u, 3u, 6u, 9u, 12u}) {
    const Aig golden = random_circuit(inputs, 150, 6, inputs);
    search::Engine e(7, golden, {});
    for (int i = 0; i < 60; ++i) {
      e.shake(1 + i % 3);
      EXPECT(e.correct());
      const Aig net = e.save();
      EXPECT(check_topological(net).has_value());
      EXPECT(static_cast<int>(net.num_ands()) == e.area());
      EXPECT(static_cast<int>(depth(net)) == e.depth());
      EXPECT(search::equivalent(net, golden));
      for (int j = 0; j < 20; ++j) e.shrink(e.depth(), 0);
      e.deepen(1, 1, 3);
      EXPECT(e.correct());
    }
  }
}

void improves_adder() {
  const Aig golden = adder(6);
  search::Options options;
  options.threads = 2;
  options.epochs = 4;
  options.epoch_ms = 100;
  search::Report report;
  const search::Front front = search::search({golden}, options, &report);
  check_front(front, golden);
  EXPECT(front.begin()->first < static_cast<int>(depth(golden)));
  // A full adder takes at least 7 gates, the first position 3 of them.
  EXPECT(front.rbegin()->second.num_ands() <= 7 * 6 - 4);
  EXPECT(report.epochs == 4 && report.threads.size() == 2);
}

void repeats() {
  const Aig golden = random_circuit(12, 200, 8, 5);
  search::Options options;
  options.threads = 3;
  options.epochs = 3;
  options.epoch_ms = 30;
  options.seed = 11;
  options.settings.retries = 5;
  const search::Front first = search::search({golden}, options);
  EXPECT(first == search::search({golden}, options));
  check_front(first, golden);
}

void joint_moves() {
  std::uint64_t taken = 0;
  for (const Aig& golden : {adder(4), random_circuit(9, 200, 8, 9), random_circuit(13, 300, 8, 13)}) {
    search::Options options;
    options.threads = 2;
    options.epochs = 3;
    options.epoch_ms = 30;
    options.settings.joint = 0.5;
    const search::Front first = search::search({golden}, options);
    EXPECT(first == search::search({golden}, options));
    check_front(first, golden);

    options.settings.joint = 1;  // nothing else
    search::Engine e(7, golden, options.settings);
    for (int i = 0; i < 600; ++i) {
      const int area = e.area(), depth = e.depth(), slack = i % 3;
      e.shrink(depth, slack);
      EXPECT(e.area() <= area + slack);
      EXPECT(e.depth() <= depth);
      EXPECT(e.correct());
    }
    taken += e.counts().joint[6];
  }
  EXPECT(taken > 0);
}

void optional_moves() {
  // The switches that are off by default also keep the function and repeat for a seed.
  for (std::uint32_t inputs : {4u, 8u, 12u}) {
    const Aig golden = random_circuit(inputs, 200, 8, inputs);
    search::Options options;
    options.threads = 3;
    options.epochs = 3;
    options.epoch_ms = 30;
    search::Settings& s = options.settings;
    s.products = 4;
    s.refactor = 0.4;
    s.late_paths = 0.5;
    s.retries = 20;
    s.retry_back = 0.7;
    s.retry_critical = 0.5;
    s.frontier = 3;
    s.laps = 3;
    s.below_near = 2;
    s.below_reach = 5;
    s.below_growth = 3;
    s.below_samples = 2;
    s.charge_running = 1;
    const search::Front first = search::search({golden}, options);
    EXPECT(first == search::search({golden}, options));
    check_front(first, golden);

    search::Engine e(7, golden, s);
    for (int i = 0; i < 100; ++i) {
      const int area = e.area(), slack = i % 3;
      e.shrink(e.depth(), slack);
      EXPECT(e.area() <= area + slack);
      EXPECT(e.correct());
    }
    // Going back restores the marked circuit, also after the function's tables were reused.
    e.mark();
    const Aig marked = e.save();
    e.shake(5);
    e.back();
    EXPECT(e.save() == marked);
    EXPECT(e.correct());
    e.forget();
    e.shake(2);
    EXPECT(e.correct());
  }
}

void corner_cases() {
  search::Options options;
  options.epochs = 1;
  options.epoch_ms = 5;
  // Constants, wires, repeated and complemented outputs, unused inputs.
  Aig wires = Aig::with_inputs(2);
  for (Lit x : {kLitFalse, kLitTrue, wires.pi_lit(0), lit_not(wires.pi_lit(1))}) wires.add_po(x);
  search::Front front = search::search({wires}, options);
  EXPECT(front.size() == 1 && front.begin()->second.num_ands() == 0);
  check_front(front, wires);
  // A gate that is constant, and one that equals an input.
  Aig hidden = Aig::with_inputs(1);
  const Lit a = hidden.pi_lit(0);
  hidden.add_po(hidden.add_and(a, lit_not(a)));
  hidden.add_po(hidden.add_and(a, a));
  front = search::search({hidden}, options);
  EXPECT(front.size() == 1 && front.begin()->second.num_ands() == 0);
  check_front(front, hidden);

  const auto rejects = [](auto run) {
    try {
      run();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  EXPECT(rejects([&] { search::search({}, options); }));
  EXPECT(rejects([&] { search::search({wires, hidden}, options); }));
  EXPECT(rejects([&] { search::search({adder(2), random_circuit(4, 30, 3, 1)}, options); }));
  EXPECT(rejects([&] { search::search({random_circuit(21, 5, 1, 1)}, options); }));
  EXPECT(rejects([&] { search::search({wires}, search::Options{}); }));
  search::Settings settings;
  EXPECT(rejects([&] { settings.set("no_such_setting", 1); }));
  EXPECT(rejects([&] { settings.set("cut_leaves", 17); }));
  EXPECT(rejects([&] { settings.set("kind_memory", 0); }));
  EXPECT(rejects([&] { settings.set("frontier", 0); }));
  EXPECT(rejects([&] { settings.set("below_growth", 0.5); }));
  EXPECT(settings.cut_leaves == search::Settings{}.cut_leaves);
  EXPECT(!search::equivalent(adder(2), random_circuit(4, 30, 3, 1)));
}

}  // namespace

int main() {
  engine_steps();
  remaps();
  shakes();
  improves_adder();
  repeats();
  joint_moves();
  optional_moves();
  corner_cases();
  if (failures) std::fprintf(stderr, "%d failures\n", failures);
  return failures != 0;
}
