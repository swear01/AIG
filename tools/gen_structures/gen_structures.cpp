// Writes src/search/structures.inc: small circuits for all 222 classes of functions of four
// inputs, found by letting the search engine walk among circuits of nearly the least size.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "rwr/rwr.hpp"
#include "search/engine.hpp"

namespace {

using namespace aig;

constexpr int kSteps = 5000, kSeeds = 4;
// Kept per class: circuits of the least size, and with one gate more. The latter often share
// more with the rest of a circuit; many more of them make the rewriter slower than they help.
constexpr std::array<std::size_t, 2> kKept{12, 4};

// A tree of multiplexers for the function.
Aig multiplexers(std::uint16_t function) {
  Aig g = Aig::with_inputs(4);
  const auto conj = [&](Lit a, Lit b) { return g.add_and(std::min(a, b), std::max(a, b)); };
  const auto make = [&](auto self, unsigned f, int v) -> Lit {
    if (f == 0) return kLitFalse;
    if (f == 0xffff) return kLitTrue;
    const unsigned mask = rwr::kVarTruth[static_cast<std::size_t>(v)];
    const int shift = 1 << v;
    const unsigned high = (f & mask) | (f & mask) >> shift;
    const unsigned low = (f & ~mask) | ((f & ~mask) << shift & 0xffff);
    if (high == low) return self(self, f, v - 1);
    const Lit x = g.pi_lit(static_cast<std::uint32_t>(v));
    const Lit a = self(self, high, v - 1), b = self(self, low, v - 1);
    return lit_not(conj(lit_not(conj(x, a)), lit_not(conj(lit_not(x), b))));
  };
  g.add_po(make(make, function, 3));
  return g;
}

// The functions of every gate and its operands, up to complement: the same for two circuits that
// differ only in the order of their gates.
std::vector<std::array<std::uint16_t, 3>> signature(const Aig& g) {
  std::vector<std::uint16_t> table(g.num_nodes(), 0);
  std::copy(rwr::kVarTruth.begin(), rwr::kVarTruth.end(), table.begin() + 1);
  const auto value = [&](Lit x) {
    return static_cast<std::uint16_t>(table[lit_id(x)] ^ (x & 1 ? 0xffff : 0));
  };
  const auto positive = [](std::uint16_t t) {
    return static_cast<std::uint16_t>(t & 1 ? ~t : t);
  };
  std::vector<std::array<std::uint16_t, 3>> result;
  for (NodeId k = g.first_and(); k < g.num_nodes(); ++k) {
    const std::uint16_t a = value(g.fanin0[k]), b = value(g.fanin1[k]);
    table[k] = a & b;
    const std::uint16_t p = positive(a), q = positive(b);
    result.push_back({positive(table[k]), std::min(p, q), std::max(p, q)});
  }
  std::sort(result.begin(), result.end());
  return result;
}

struct Found {
  Aig net;
  int depth, order;
};

std::vector<Aig> circuits(std::uint16_t function) {
  std::map<int, std::map<std::vector<std::array<std::uint16_t, 3>>, Found>> found;  // by size
  int order = 0;
  for (int seed = 1; seed <= kSeeds; ++seed) {
    search::Engine e(static_cast<std::uint64_t>(seed), multiplexers(function), {});
    for (int i = 0; i < kSteps; ++i) {
      const int least = found.empty() ? 99 : found.begin()->first;
      const int slack = e.pick(8) ? 0 : e.pick(3);
      if (!e.shrink(64, e.area() + slack > least + 3 ? 0 : slack) && i > 0) continue;
      if (e.area() > least + 1) continue;
      Aig net = e.save();
      auto key = signature(net);
      const int level = static_cast<int>(depth(net));
      found[e.area()].try_emplace(std::move(key), Found{std::move(net), level, order++});
    }
  }
  std::vector<Aig> result;
  const int least = found.begin()->first;
  for (std::size_t more = 0; more < kKept.size(); ++more) {
    std::vector<const Found*> list;
    for (const auto& [key, f] : found[least + static_cast<int>(more)]) list.push_back(&f);
    std::sort(list.begin(), list.end(), [](const Found* x, const Found* y) {
      return std::pair(x->depth, x->order) < std::pair(y->depth, y->order);
    });
    // Half of them the shallowest, the others at even distances.
    const std::size_t half = kKept[more] / 2, rest = list.size() - std::min(half, list.size());
    for (std::size_t i = 0; i < std::min(kKept[more], list.size()); ++i)
      result.push_back(
          (i < half || list.size() <= kKept[more] ? list[i]
                                                  : list[half + (i - half) * rest /
                                                                    (kKept[more] - half)])
              ->net);
    if (least == 0) break;
  }
  return result;
}

}  // namespace

int main() {
  std::string nodes, records;
  int count = 0;
  const auto text = [](auto... x) { return (std::to_string(x) + ...); };
  for (int c = 0; c < rwr::kNumClasses; ++c)
    for (const Aig& g : circuits(rwr::class_truth(static_cast<std::uint8_t>(c)))) {
      records += "    {" + text(c) + ", " + text(count) + ", " + text(g.num_ands()) + ", " +
                 text(g.pos[0]) + "},\n";
      for (NodeId k = g.first_and(); k < g.num_nodes(); ++k)
        nodes += "{" + text(g.fanin0[k]) + ", " + text(g.fanin1[k]) + "}," +
                 (++count % 8 ? " " : "\n    ");
    }
  std::printf(
      "// Generated by tools/gen_structures. Do not edit.\n\n"
      "constexpr Node kNodes[] = {\n    %s\n};\n\nconstexpr Record kRecords[] = {\n%s};\n",
      nodes.c_str(), records.c_str());
}
