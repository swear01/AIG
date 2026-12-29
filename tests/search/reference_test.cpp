// The CPU search against brute force: every function is compared for all inputs by code that the
// search does not use. Functions that differ in one or two patterns get most of the attention,
// because random circuits hardly ever have any.
#include <algorithm>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

#include "reference.hpp"
#include "search/engine.hpp"
#include "search/search.hpp"
#include "search/sweep.hpp"

namespace {

using namespace aig;

int failures = 0;
void expect(bool ok, const char* what, int line, unsigned long long seed) {
  if (ok) return;
  std::fprintf(stderr, "line %d, case %llu: %s\n", line, seed, what);
  ++failures;
}
#define EXPECT(x, seed) expect((x), #x, __LINE__, (seed))

struct Builder {
  Aig net;
  Lit both(Lit a, Lit b) { return net.add_and(std::min(a, b), std::max(a, b)); }
  Lit either(Lit a, Lit b) { return lit_not(both(lit_not(a), lit_not(b))); }
  Lit differ(Lit a, Lit b) {
    const Lit one = either(a, b), two = both(a, b);
    return both(one, lit_not(two));
  }
  // 1 for a single assignment of the inputs, joined in a random order.
  Lit only(std::uint32_t row, std::mt19937_64& rng) {
    std::vector<Lit> parts;
    for (std::uint32_t i = 0; i < net.num_pis; ++i)
      parts.push_back(net.pi_lit(i) ^ (~row >> i & 1));
    for (std::size_t i = parts.size(); i > 1; --i) std::swap(parts[i - 1], parts[rng() % i]);
    Lit x = parts[0];
    for (std::size_t i = 1; i < parts.size(); ++i) x = both(x, parts[i]);
    return x;
  }
  Lit random(int gates, std::mt19937_64& rng) {
    Lit x = kLitFalse;
    for (int i = 0; i < gates; ++i) {
      const auto pick = [&] {
        const auto k = 1 + static_cast<NodeId>(rng() % (net.num_nodes() - 1));
        return make_lit(k, rng() & 1);
      };
      const Lit a = pick(), b = pick();
      x = rng() % 3 ? both(a, b) : differ(a, b);
    }
    return x;
  }
};

// A function, and others that differ from it in one pattern or in two whose numbers differ in one
// or two bits. The latter are far apart in a truth table, but at related places in its words.
Aig near_misses(std::uint32_t inputs, int bases, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  Builder b{Aig::with_inputs(inputs)};
  const std::uint32_t rows = 1u << inputs;
  for (int n = 0; n < bases; ++n) {
    const Lit base = n % 2 ? b.random(40, rng) : kLitFalse;
    b.net.add_po(base);
    for (std::uint32_t i = 0; i < inputs; ++i)
      for (std::uint32_t j = i; j < inputs; ++j) {
        const auto row = static_cast<std::uint32_t>(rng() % rows);
        const Lit one = b.only(row, rng), two = b.only(row ^ (1u << i | 1u << j), rng);
        const Lit x = b.either(one, two);
        b.net.add_po(base == kLitFalse ? x : b.differ(base, x));
        if (i == j) b.net.add_po(b.differ(base, one));
      }
  }
  return b.net;
}

// Equal functions are found, and only those.
void twins(const Aig& net, std::uint64_t seed) {
  std::uint64_t work = 0;
  const std::vector<NodeId> order = search::needed_gates(net, true);
  const std::vector<int> found = search::twins(net, order, work);
  const std::vector<reference::Bits> value = reference::values(net);
  std::map<reference::Bits, NodeId> first;
  int wrong = 0;
  const auto visit = [&](NodeId k) {
    reference::Bits t = value[k];
    const bool inverted = t[0];
    if (inverted) t.flip();
    const NodeId same = first.emplace(t, k).first->second;
    wrong += found[k] != static_cast<int>(2 * same + (inverted != value[same][0]));
  };
  for (NodeId k = 0; k < net.first_and(); ++k) visit(k);
  for (NodeId k : order) visit(k);
  EXPECT(wrong == 0, seed);
}

void passes() {
  std::uint64_t work = 0;
  for (std::uint32_t inputs = 1; inputs <= 12; ++inputs) {
    const Aig net = near_misses(inputs, inputs < 10 ? 4 : 2, inputs);
    twins(net, inputs);
    const Aig swept = search::sweep(net, work);
    EXPECT(reference::same_function(swept, net), inputs);
    EXPECT(reference::used_gates(swept) == swept.num_ands(), inputs);
    // One wrong pattern is enough to refuse a circuit.
    const std::vector<std::uint64_t> tables = search::outputs(net);
    EXPECT(search::computes(swept, tables, work), inputs);
    std::mt19937_64 rng(inputs);
    Builder b{net};
    const auto o = static_cast<std::size_t>(rng() % net.pos.size());
    const auto row = static_cast<std::uint32_t>(rng());
    const Lit x = b.differ(net.pos[o], b.only(row, rng));
    b.net.pos[o] = x;
    EXPECT(!search::computes(b.net, tables, work), inputs);
    EXPECT(!search::equivalent(b.net, net), inputs);
  }
}

// Small circuits through the engine and the whole search, with functions of few ones.
void searches() {
  for (std::uint64_t seed = 0; seed < 24; ++seed) {
    const auto inputs = static_cast<std::uint32_t>(1 + seed % 8);
    std::mt19937_64 rng(seed);
    Builder b{Aig::with_inputs(inputs)};
    for (int i = 0; i < 3; ++i) {
      const auto row = static_cast<std::uint32_t>(rng());
      const std::uint32_t beside = row ^ (1u << rng() % inputs);
      const Lit one = b.only(row, rng), two = b.only(beside, rng);
      const Lit near = b.either(one, two);
      b.net.add_po(i ? b.differ(b.random(20, rng), near) : near);
    }
    search::Engine e(seed, b.net, {});
    for (int i = 0; i < 200; ++i) {
      e.shrink(e.depth(), i % 4 == 0);
      if (i % 40 == 0) e.shake(2);
      if (i % 20 == 0) e.deepen(std::max(1, e.depth() - 1), 1);
      if (i % 20 == 0) EXPECT(reference::same_function(e.save(), b.net), seed);
    }
    search::Options options;
    options.seed = seed;
    options.threads = 1 + static_cast<int>(seed % 3);
    options.epochs = 3;
    options.epoch_ms = 3;
    options.settings.rebuild = seed % 2 ? 0.5 : 0;
    options.settings.opening = seed % 3 == 0;
    options.settings.ladder = seed % 4 < 2 ? 0.5 : 0;
    options.settings.rebuild_trees = 0.5;
    options.settings.lag = static_cast<double>(1 + seed % 4);
    std::uint32_t last = ~0u;
    for (const auto& [level, net] : search::search({b.net}, options)) {
      EXPECT(reference::same_function(net, b.net), seed);
      EXPECT(static_cast<int>(depth(net)) == level, seed);
      EXPECT(reference::used_gates(net) == net.num_ands(), seed);
      EXPECT(net.num_ands() < last, seed);
      last = net.num_ands();
    }
  }
}

}  // namespace

int main() {
  passes();
  searches();
  if (failures) std::fprintf(stderr, "%d failures\n", failures);
  return failures != 0;
}
