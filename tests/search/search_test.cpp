// The CPU search: results are equivalent, respect the front, and repeat for a seed.
#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "cpu/balance.hpp"
#include "cpu/blend.hpp"
#include "search/engine.hpp"
#include "cpu/mapper.hpp"
#include "cpu/nh.hpp"
#include "cpu/rewriter.hpp"
#include "search/search.hpp"
#include "cpu/structures.hpp"
#include "cpu/sweep.hpp"

namespace {

using namespace aig;

int failures = 0;
void expect(bool ok, const char* what, int line) {
  if (ok) return;
  std::fprintf(stderr, "line %d: %s\n", line, what);
  ++failures;
}
#define EXPECT(x) expect((x), #x, __LINE__)

search::Front checked_search(const std::vector<Aig>& starts, const search::Options& options,
                             search::Report* report = nullptr) {
  search::Report local;
  if (!report) report = &local;
  auto front = search::search(starts, options, report);
  EXPECT(report->rejected_passes == 0);
  return front;
}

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

// Number of ones among the inputs: many equal functions that meet while gates change.
Aig ones(std::uint32_t inputs) {
  Aig g = Aig::with_inputs(inputs);
  const auto conj = [&](Lit a, Lit b) { return g.add_and(std::min(a, b), std::max(a, b)); };
  std::vector<Lit> sum(5, kLitFalse);
  for (std::uint32_t i = 0; i < inputs; ++i) {
    Lit carry = g.pi_lit(i);
    for (Lit& bit : sum) {
      const Lit neither = conj(lit_not(bit), lit_not(carry));
      const Lit both = conj(bit, carry);
      bit = conj(lit_not(both), lit_not(neither));
      carry = both;
    }
  }
  for (Lit bit : sum) g.add_po(bit);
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
    for (int i = 0; i < 10 && e.deepen(1, 1); ++i) {
      EXPECT(e.correct());
      EXPECT(search::equivalent(e.save(), golden));
    }
  }
}

void consistency() {
  // The engine updates only what a step changes. Compare all of it with the gates: levels, use
  // counts, order, tables and samples.
  const auto walk = [](const Aig& golden, std::uint64_t seed, int steps) {
    search::Engine e(seed, golden, {});
    EXPECT(e.consistent());
    for (int i = 0; i < steps; ++i) {
      if (i % 5 == 0) e.shake(3);
      e.shrink(e.depth(), 2);
      if (!e.consistent() || e.depth() != static_cast<int>(depth(e.save()))) {
        std::fprintf(stderr, "seed %llu, step %d\n", static_cast<unsigned long long>(seed), i);
        EXPECT(!"the engine disagrees with its gates");
        return;
      }
    }
    for (int i = 0; i < 5 && e.deepen(std::max(1, e.depth() - 1), 1); ++i) EXPECT(e.consistent());
    EXPECT(search::equivalent(e.save(), golden));
  };
  // These walks replace an operand of a new gate by a shallower equal gate in the same step.
  for (std::uint64_t seed : {1000800ull, 3000473ull}) walk(ones(6), seed, 500);
  for (std::uint32_t inputs : {1u, 4u, 7u, 10u, 12u})
    walk(random_circuit(inputs, 150, 6, inputs), 3, 100);
  walk(adder(5), 1, 200);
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
      e.deepen(1, 1);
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
  const search::Front front = checked_search({golden}, options, &report);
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
  for (const double lag : {1.0, 3.0, 50.0}) {  // the last one: no exchange at all
    options.epochs = 6;
    options.settings.lag = lag;
    options.settings.opening = lag > 1;
    search::Report report;
    const search::Front first = checked_search({golden}, options, &report);
    EXPECT(report.epochs == options.epochs);
    EXPECT(first == checked_search({golden}, options));
    check_front(first, golden);
  }
}

void corner_cases() {
  search::Options options;
  options.epochs = 1;
  options.epoch_ms = 5;
  // Constants, wires, repeated and complemented outputs, unused inputs.
  Aig wires = Aig::with_inputs(2);
  for (Lit x : {kLitFalse, kLitTrue, wires.pi_lit(0), lit_not(wires.pi_lit(1))}) wires.add_po(x);
  search::Front front = checked_search({wires}, options);
  EXPECT(front.size() == 1 && front.begin()->second.num_ands() == 0);
  check_front(front, wires);
  // A gate that is constant, and one that equals an input.
  Aig hidden = Aig::with_inputs(1);
  const Lit a = hidden.pi_lit(0);
  hidden.add_po(hidden.add_and(a, lit_not(a)));
  hidden.add_po(hidden.add_and(a, a));
  front = checked_search({hidden}, options);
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
  EXPECT(rejects([&] { checked_search({}, options); }));
  EXPECT(rejects([&] { checked_search({wires, hidden}, options); }));
  EXPECT(rejects([&] { checked_search({adder(2), random_circuit(4, 30, 3, 1)}, options); }));
  EXPECT(rejects([&] { checked_search({random_circuit(21, 5, 1, 1)}, options); }));
  EXPECT(rejects([&] { search::Engine(1, random_circuit(40, 5, 1, 1), search::Settings{}); }));
  EXPECT(rejects([&] { checked_search({wires}, search::Options{}); }));
  search::Settings settings;
  EXPECT(rejects([&] { settings.set("no_such_setting", 1); }));
  EXPECT(rejects([&] { settings.set("cut_leaves", 17); }));
  EXPECT(rejects([&] { settings.set("kind_memory", 0); }));
  EXPECT(rejects([&] { settings.set("rebuild_steps", 0); }));
  EXPECT(rejects([&] { settings.set("lag", 0.5); }));
  EXPECT(rejects([&] { settings.set("ladder_points", 0); }));
  EXPECT(rejects([&] { settings.set("ladder_kept", 0); }));
  EXPECT(settings.cut_leaves == search::Settings{}.cut_leaves);
  EXPECT(!search::equivalent(adder(2), random_circuit(4, 30, 3, 1)));
}

void whole_passes() {
  // Every pass keeps the function; mapping reaches its depth and rewriting never adds gates.
  std::mt19937_64 rng(5);
  cpu::Mapper mapper;
  cpu::Rewriter rewriter;
  std::uint64_t work = 0;
  for (std::uint32_t inputs : {1u, 3u, 6u, 9u, 13u}) {
    const Aig golden = inputs == 6 ? adder(3) : random_circuit(inputs, 300, 7, inputs);
    Aig net = golden;
    for (int i = 0; i < 40; ++i) {
      const int before = static_cast<int>(depth(net)), area = static_cast<int>(net.num_ands());
      if (i % 2 == 0) {
        cpu::Mapper::Options o;
        o.leaves = 2 + i / 2 % 5;
        o.cuts = 1 + i % 7;
        o.flow_passes = i % 3;
        o.exact_passes = i % 4;
        o.noise = 0.1 * (i % 3);
        o.trees = i % 8 < 4;
        net = mapper.run(net, i % 4 ? before : 0, o, rng, work);
        if (o.leaves == 2 && o.cuts > 1) EXPECT(static_cast<int>(depth(net)) <= before);
      } else {
        cpu::Rewriter::Options o;
        o.cuts = 1 + i % 9;
        o.leaves = i % 4 == 1 ? 4 : 5 + i % 8;
        o.least = i % 3 != 0;
        o.keep_depth = i % 5 != 0;
        if (i % 8 > 4) o.added = i / 8 % 4;
        net = rewriter.run(net, 0, o, rng, work);
        EXPECT(static_cast<int>(net.num_ands()) <= area);
        if (o.keep_depth) EXPECT(static_cast<int>(depth(net)) <= before);
        const Aig swept = cpu::sweep(net, work);
        EXPECT(swept.num_ands() <= net.num_ands());
        EXPECT(depth(swept) <= depth(net));
        net = swept;
      }
      EXPECT(check_topological(net).has_value());
      EXPECT(search::equivalent(net, golden));
    }
  }
  EXPECT(work > 0);
  // In the search.
  search::Options options;
  options.threads = 2;
  options.epochs = 3;
  options.epoch_ms = 30;
  options.settings.rebuild = 0.6;
  options.settings.rebuild_between = 0.5;
  options.settings.rebuild_trees = 0.5;
  const Aig golden = random_circuit(10, 400, 6, 3);
  for (double polish : {0.0, 0.3, 1.0}) {
    options.settings.polish = polish;
    options.settings.pause = polish > 0;
    const search::Front first = checked_search({golden}, options);
    EXPECT(first == checked_search({golden}, options));
    check_front(first, golden);
  }
}

// Simulation in pieces finds the outputs and any difference, also in the last piece.
void streams() {
  std::uint64_t work = 0;
  for (std::uint32_t inputs : {1u, 5u, 10u, 12u, 13u, 15u}) {
    const Aig golden = random_circuit(inputs, 200, 5, inputs + 40);
    const std::vector<std::uint64_t> tables = cpu::outputs(golden);
    const std::size_t words = cpu::table_words(inputs);
    EXPECT(tables.size() == words * golden.num_pos());
    EXPECT(cpu::computes(golden, tables, work));
    EXPECT(cpu::computes(cpu::sweep(golden, work), tables, work));
    for (std::size_t at : {std::size_t{0}, words - 1, tables.size() - 1}) {
      std::vector<std::uint64_t> other = tables;
      other[at] ^= std::uint64_t{1} << 63;
      EXPECT(!cpu::computes(golden, other, work));
    }
    Aig more = golden;
    more.add_po(kLitTrue);
    EXPECT(!cpu::computes(more, tables, work));
    // One gate more that is 1 for a single pattern.
    Aig wrong = golden;
    Lit all = kLitTrue;
    for (std::uint32_t i = 0; i < inputs; ++i)
      all = all == kLitTrue ? wrong.pi_lit(i) : wrong.add_and(std::min(all, wrong.pi_lit(i)),
                                                             std::max(all, wrong.pi_lit(i)));
    const Lit out = wrong.pos[0];
    const Lit x = wrong.add_and(std::min(out, all), std::max(out, all));
    const Lit y = lit_not(wrong.add_and(std::min(lit_not(out), lit_not(all)),
                                        std::max(lit_not(out), lit_not(all))));
    wrong.pos[0] = lit_not(wrong.add_and(std::min(y, lit_not(x)), std::max(y, lit_not(x))));
    EXPECT(!cpu::computes(wrong, tables, work));  // the inverse of out ^ all
  }
}

// The library has the function of every class.
void library() {
  for (int c = 0; c < rwr::kNumClasses; ++c) {
    const auto cls = static_cast<std::uint8_t>(c);
    const auto all = cpu::structures(cls);
    EXPECT(!all.empty());
    for (const rwr::Subgraph& g : all) EXPECT(rwr::subgraph_truth(g) == rwr::class_truth(cls));
  }
}

// Balancing never makes an output later; a combination is no larger than its first version, nor
// deeper than the limit.
void versions() {
  std::mt19937_64 rng(4);
  std::uint64_t work = 0;
  for (std::uint32_t inputs : {1u, 3u, 6u, 9u, 13u}) {
    const Aig golden = inputs == 6 ? adder(3) : random_circuit(inputs, 300, 7, inputs + 60);
    std::vector<Aig> list{golden};
    for (int i = 0; i < 12; ++i) {
      cpu::Rewriter::Options o;
      o.least = 0;
      o.leaves = i % 2 ? 8 : 4;
      o.keep_depth = i % 3 != 0;
      Aig net = cpu::Rewriter().run(list.back(), 0, o, rng, work);
      const Aig balanced = cpu::balance(net, rng, work);
      EXPECT(check_topological(balanced).has_value());
      EXPECT(search::equivalent(balanced, golden));
      EXPECT(depth(balanced) <= depth(net));
      list.push_back(i % 4 ? net : balanced);
      std::vector<Aig> some(list.end() - std::min<std::ptrdiff_t>(4, std::ssize(list)), list.end());
      std::reverse(some.begin(), some.end());
      const int first = static_cast<int>(depth(some[0])), limit = i % 2 ? first + 2 : 0;
      const Aig mixed = cpu::blend(some, limit, rng, work);
      EXPECT(check_topological(mixed).has_value());
      EXPECT(search::equivalent(mixed, golden));
      EXPECT(mixed.num_ands() <= some[0].num_ands());
      EXPECT(static_cast<int>(depth(mixed)) <= std::max(first, limit));
    }
  }
}

// One enumeration of cuts for several depths, and the passes that open a search.
void several_depths() {
  std::mt19937_64 rng(9);
  cpu::Mapper mapper;
  std::uint64_t work = 0;
  for (std::uint32_t inputs : {1u, 6u, 9u, 13u}) {
    const Aig golden = inputs == 6 ? adder(3) : random_circuit(inputs, 300, 7, inputs);
    const int before = static_cast<int>(depth(golden));
    const std::vector<int> goals{1, before, before + 3};
    for (int i = 0; i < 20; ++i) {
      cpu::Mapper::Options o;
      o.leaves = 2 + i % 5;
      o.cuts = 1 + i % 9;
      o.exact_passes = i % 3;
      o.noise = 0.1 * (i % 3);
      o.trees = i % 2;
      int results = 0;
      mapper.run(golden, goals, 1 + i % 4, o, rng, work, [&](Aig net) {
        EXPECT(check_topological(net).has_value());
        EXPECT(search::equivalent(net, golden));
        ++results;
        return true;
      });
      EXPECT(results == 3);
      mapper.run(golden, goals, 2, o, rng, work, [&](Aig) { return --results > 1; });
      EXPECT(results == 1);
    }
  }
  search::Options options;
  options.epochs = 4;
  options.epoch_ms = 30;
  options.settings.rebuild = 0.6;
  options.settings.opening = 2;
  options.settings.ladder = 0.7;
  options.settings.retries = 5;
  const Aig golden = random_circuit(10, 400, 6, 3);
  std::uint64_t ignored = 0;
  const std::vector<Aig> starts{golden, cpu::Rewriter().run(golden, 0, {}, rng, ignored)};
  for (int threads : {1, 3}) {
    options.threads = threads;
    const search::Front first = checked_search(starts, options);
    EXPECT(first == checked_search(starts, options));
    check_front(first, golden);
  }
}

// Reference NH, including both 32-bit wraps, the full key offsets and complement handling.
void keyed_sums() {
  using Word = std::uint64_t;
  constexpr std::size_t words = std::size_t{1} << (search::kMaxInputs - 6);
  std::vector<Word> input(words);
  std::mt19937_64 data(42);
  for (auto& x : input) x = data();
  input[0] = 0xfffffffffffffffeull;
  std::mt19937_64 keys(0x6a09e667f3bcc909ull);
  cpu::detail::Summary::Digest expected{};
  for (Word& sum : expected)
    for (Word x : input) {
      const Word k = keys();
      constexpr Word mask = 0xffffffff;
      sum += (((x & mask) + (k & mask)) & mask) * (((x >> 32) + (k >> 32)) & mask);
    }
  for (int phase = 0; phase < 2; ++phase) {
    cpu::detail::Summary s;
    for (std::size_t w = 0; w < words; w += 64) s.add(input.data() + w, w, 64);
    EXPECT(s.digest() == expected);
    EXPECT(cpu::detail::first_sum(input.data(), words) == expected[0]);
    for (auto& x : input) x = ~x;
  }
}

// In lane 1 the two products are identical, even with different multipliers.
// The remaining pieces are all zero. Verify both polarities and the shared twins path.
void digest_collision() {
  Aig net = Aig::with_inputs(13);
  const auto both = [&](Lit a, Lit b) { return net.add_and(std::min(a, b), std::max(a, b)); };
  constexpr std::uint64_t seed = 2 * 0xc2b2ae3d27d4eb4full;
  for (unsigned variant = 0; variant < 4; ++variant) {
    Lit sum = kLitFalse;
    unsigned at = 1;
    const auto append = [&](std::uint64_t word) {
      for (unsigned b = 0; b < 64; ++b) {
        if (!((word >> b) & 1)) continue;
        Lit term = kLitTrue;
        for (unsigned i = 0; i < net.num_pis; ++i) {
          const Lit x = net.pi_lit(i) ^ (~(64 * at + b) >> i & 1);
          term = term == kLitTrue ? x : both(term, x);
        }
        sum = sum == kLitFalse ? term : lit_not(both(lit_not(sum), lit_not(term)));
      }
      at += 16;
    };
    if (variant < 2) {
      append(seed ^ (variant ? 0xfe5cd6a500000000ull : 0x9e3779b1ull));
    } else {
      // A single changed bit, cancelled by three common words in the old recurrence.
      append(seed ^ (variant & 1));
      append(0x1b74e239922196d3ull);
      append(0x354ee080218d6a69ull);
      append(0x5b41ca4b54934a59ull);
    }
    net.add_po(sum);
    net.add_po(lit_not(sum));
  }
  std::uint64_t work = 0;
  const auto twin = cpu::twins(net, cpu::needed_gates(net, false), work);
  EXPECT(twin[lit_id(net.pos[0])] != twin[lit_id(net.pos[2])]);
  EXPECT(twin[lit_id(net.pos[4])] != twin[lit_id(net.pos[6])]);
  EXPECT(search::equivalent(net, cpu::sweep(net, work)));
}

// Functions that are 1 on two inputs only. A digest that mixes the halves of a word too little
// takes some of them for constant, because the second input cancels what the first one changed.
void sparse_functions() {
  constexpr std::uint32_t kInputs = 12;
  Aig net = Aig::with_inputs(kInputs);
  const auto conj = [&](Lit a, Lit b) { return net.add_and(std::min(a, b), std::max(a, b)); };
  const auto only = [&](std::uint32_t input) {
    Lit x = kLitTrue;
    for (std::uint32_t i = 0; i < kInputs; ++i) {
      const Lit y = net.pi_lit(i) ^ (~input >> i & 1);
      x = x == kLitTrue ? y : conj(x, y);
    }
    return x;
  };
  for (const std::uint32_t apart : {16u, 32u})  // words
    for (std::uint32_t bit = 0; bit < 64; ++bit) {
      const std::uint32_t first = 3 * 64 + bit, second = (3 + apart) * 64 + (bit + 32) % 64;
      net.add_po(lit_not(conj(lit_not(only(first)), lit_not(only(second)))));
    }
  std::uint64_t work = 0;
  EXPECT(search::equivalent(net, cpu::sweep(net, work)));
}

// Every gate of a result is used. Merging a gate frees the gates that only it used.
void unused_gates() {
  std::uint64_t work = 0;
  // Two ways to build x & y & z. After the merge nothing uses the first gate of the second way.
  Aig two = Aig::with_inputs(3);
  const Lit x = two.pi_lit(0), y = two.pi_lit(1), z = two.pi_lit(2);
  two.add_po(two.add_and(z, two.add_and(x, y)));
  two.add_po(two.add_and(x, two.add_and(y, z)));
  EXPECT(cpu::sweep(two, work).num_ands() == 2);

  const auto all_used = [](const Aig& net) {
    return cpu::needed_gates(net, false).size() == net.num_ands();
  };
  for (std::uint64_t seed = 0; seed < 200; ++seed) {
    const auto inputs = static_cast<std::uint32_t>(1 + seed % 12);
    const Aig golden = random_circuit(inputs, 200, 5, seed + 500);
    const Aig swept = cpu::sweep(golden, work);
    EXPECT(all_used(swept));
    EXPECT(depth(swept) <= depth(golden));
    EXPECT(search::equivalent(swept, golden));
  }
  // A search that ends before its first exchange returns the starts, which it swept.
  search::Options options;
  options.cpu_seconds = 1e-9;
  options.epoch_ms = 1;
  search::Report report;
  const search::Front front = search::search({two}, options, &report);
  EXPECT(report.epochs == 0 && front.size() == 1 && front.begin()->second.num_ands() == 2);
}

// The engine finds that a gate is constant or equal to another one, whichever inputs the functions
// depend on. In a part of the truth table many inputs do not change.
void equal_gates() {
  for (std::uint32_t inputs = 13; inputs <= 20; ++inputs) {
    std::mt19937_64 rng(inputs);
    Aig once = Aig::with_inputs(inputs), twice = once;
    const auto conj = [](Aig& g, Lit a, Lit b) {
      return g.add_and(std::min(a, b), std::max(a, b));
    };
    for (int i = 0; i < 40; ++i) {
      std::vector<Lit> x;
      for (std::uint32_t v = 0; v < inputs; ++v) x.push_back(once.pi_lit(v) ^ (rng() & 1));
      std::shuffle(x.begin(), x.end(), rng);
      for (Aig* g : {&once, &twice})
        g->add_po(conj(*g, conj(*g, x[0], x[1]), conj(*g, x[2], x[3])));
    }
    for (std::size_t i = 0, n = twice.pos.size(); i < n; ++i) {  // the same, joined differently
      const NodeId k = lit_id(once.pos[i]), p = lit_id(once.fanin0[k]), q = lit_id(once.fanin1[k]);
      twice.add_po(conj(twice, conj(twice, once.fanin0[p], once.fanin1[q]),
                        conj(twice, once.fanin1[p], once.fanin0[q])));
      // Never 1.
      twice.add_po(conj(twice, once.pos[i], conj(twice, lit_not(once.fanin0[p]), once.fanin1[q])));
    }
    const int area = search::Engine(1, once, {}).area();
    search::Engine e(1, twice, {});
    EXPECT(e.area() == area);
    EXPECT(e.consistent());
  }
}

// A step can leave equal gates in the engine; the circuits of the front must not have any.
void merged_gates() {
  std::uint64_t work = 0;
  for (std::uint64_t seed = 5; seed <= 10; ++seed) {
    search::Options o;
    o.seed = seed;
    o.epochs = 4;
    o.epoch_ms = 20;
    o.settings.opening = 0;
    for (const auto& [depth, net] : search::search({ones(9)}, o)) {
      const Aig swept = cpu::sweep(net, work);
      EXPECT(swept.num_ands() == net.num_ands());
    }
  }
}

}  // namespace

int main() {
  // Snapshot of the registered CPU search profile. Check all shared settings.
  const aig::search::Settings defaults;
  EXPECT(defaults.divisors == 1024);
  EXPECT(defaults.pair_factors == 64);
  EXPECT(defaults.outer_factors == 6);
  EXPECT(defaults.xor_checks == 16);
  EXPECT(defaults.selectors == 3);
  EXPECT(defaults.enough == 24);
  EXPECT(defaults.checks == 6);
  EXPECT(defaults.sample_grow == 0.2);
  EXPECT(defaults.sample_shrink == 0.02);
  EXPECT(defaults.balance_leaves == 24);
  EXPECT(defaults.expand_levels == 8);
  EXPECT(defaults.cut_leaves == 10);
  EXPECT(defaults.cubes == 40);
  EXPECT(defaults.cut_checks == 12);
  EXPECT(defaults.depth_memory == 8);
  EXPECT(defaults.critical_samples == 3);
  EXPECT(defaults.reach == 3);
  EXPECT(defaults.cleanup == 20);
  EXPECT(defaults.patience == 600);
  EXPECT(defaults.uphill == 2);
  EXPECT(defaults.uphill_probability == 0.1);
  EXPECT(defaults.start_probability == 0.1);
  EXPECT(defaults.dive_probability == 0.3);
  EXPECT(defaults.drift_probability == 1);
  EXPECT(defaults.exchange_low == 0.3);
  EXPECT(defaults.exchange_high == 5);
  EXPECT(defaults.growth == 1.8);
  EXPECT(defaults.depth_bias == 2);
  EXPECT(defaults.stride == 0.1);
  EXPECT(defaults.kind_power == 1);
  EXPECT(defaults.kind_least == 0.1);
  EXPECT(defaults.kind_memory == 300);
  EXPECT(defaults.remap_probability == 0.2);
  EXPECT(defaults.remap_leaves == 6);
  EXPECT(defaults.remap_cuts == 8);
  EXPECT(defaults.retries == 200);
  EXPECT(defaults.retry_moves == 4);
  EXPECT(defaults.retry_walk == 200);
  EXPECT(defaults.rebuild == 0.2);
  EXPECT(defaults.polish == 0.3);
  EXPECT(defaults.pause == 1);
  EXPECT(defaults.rebuild_trees == 0.5);
  EXPECT(defaults.rebuild_between == 0.5);
  EXPECT(defaults.opening == 2);
  EXPECT(defaults.ladder == 0.5);

  streams();
  library();
  versions();
  several_depths();
  whole_passes();
  sparse_functions();
  digest_collision();
  keyed_sums();
  unused_gates();
  merged_gates();
  engine_steps();
  consistency();
  equal_gates();
  remaps();
  shakes();
  improves_adder();
  repeats();
  corner_cases();
  if (failures) std::fprintf(stderr, "%d failures\n", failures);
  return failures != 0;
}
