// Merging and slicing of random small graphs, checked against complete truth tables.
#include <array>
#include <bitset>
#include <cstdint>
#include <optional>
#include <random>
#include <vector>

#include "aig/aiger.hpp"
#include "merge.hpp"
#include "test_util.hpp"

using namespace aig;
using namespace aig::step_check;

namespace {

constexpr std::uint32_t kPis = 6;
using Table = std::uint64_t;  // one bit per assignment of the 6 inputs
constexpr std::array<Table, kPis> kInputTable{0xaaaaaaaaaaaaaaaa, 0xcccccccccccccccc,
                                              0xf0f0f0f0f0f0f0f0, 0xff00ff00ff00ff00,
                                              0xffff0000ffff0000, 0xffffffff00000000};

template <class Word>
Word at(const std::vector<Word>& values, Lit l) {
  return lit_is_complement(l) ? ~values[lit_id(l)] : values[lit_id(l)];
}

std::vector<Table> tables(const Aig& g) {
  std::vector<Table> t(g.num_nodes(), 0);
  for (std::uint32_t i = 0; i < g.num_pis; ++i) t[i + 1] = kInputTable[i];
  for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) {
    t[id] = at(t, g.fanin0[id]) & at(t, g.fanin1[id]);
  }
  return t;
}

Aig random_graph(std::mt19937& rng, std::uint32_t ands, std::uint32_t pos) {
  Aig g = Aig::with_inputs(kPis);
  const auto literal = [&] { return static_cast<Lit>(rng() % (2 * g.num_nodes())); };
  for (std::uint32_t i = 0; i < ands; ++i) {
    const Lit a = literal();
    g.add_and(a, literal());
  }
  for (std::uint32_t i = 0; i < pos; ++i) g.add_po(literal());
  return g;
}

// The same functions with every AND rebuilt in a random way, some of them redundantly.
Aig restructure(const Aig& g, std::mt19937& rng) {
  Aig out = Aig::with_inputs(g.num_pis);
  std::vector<Lit> map(g.num_nodes(), kLitFalse);
  for (NodeId id = 1; id < g.first_and(); ++id) map[id] = make_lit(id);
  const auto mapped = [&](Lit l) { return lit_not_cond(map[lit_id(l)], lit_is_complement(l)); };
  for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) {
    const Lit a = mapped(g.fanin0[id]);
    const Lit b = mapped(g.fanin1[id]);
    const Lit extra = make_lit(1 + rng() % g.num_pis);
    switch (rng() % 4) {
      case 0: map[id] = out.add_and(a, b); break;
      case 1: map[id] = out.add_and(b, out.add_and(a, b)); break;
      case 2: map[id] = out.add_and(a, lit_not(out.add_and(a, lit_not(b)))); break;
      default: {  // (a & b & extra) | (a & b & !extra)
        const Lit high = out.add_and(a, out.add_and(b, extra));
        const Lit low = out.add_and(out.add_and(a, b), lit_not(extra));
        map[id] = lit_not(out.add_and(lit_not(high), lit_not(low)));
      }
    }
  }
  for (Lit po : g.pos) out.add_po(mapped(po));
  return out;
}

void check_map(const Aig& source, const std::vector<Lit>& map, const Aig& merged) {
  const auto want = tables(source);
  const auto got = tables(merged);
  bool equal = map.size() == want.size();
  for (NodeId id = 0; equal && id < source.num_nodes(); ++id) equal = want[id] == at(got, map[id]);
  CHECK(equal);
}

// Compares the slices on every assignment of at most 14 inputs; nullopt with more.
std::optional<bool> slices_equal(const Slices& s) {
  if (s.a.num_pis > 14) return std::nullopt;
  using Row = std::bitset<1 << 14>;
  const auto outputs = [](const Aig& g) {
    std::vector<Row> v(g.num_nodes());
    for (std::uint32_t i = 0; i < g.num_pis; ++i) {
      for (std::size_t row = 0; row < v[0].size(); ++row) v[i + 1][row] = ((row >> i) & 1) != 0;
    }
    for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) {
      v[id] = at(v, g.fanin0[id]) & at(v, g.fanin1[id]);
    }
    std::vector<Row> out;
    for (Lit po : g.pos) out.push_back(at(v, po));
    return out;
  };
  return outputs(s.a) == outputs(s.b);
}

int g_closed = 0, g_slices_equal = 0, g_slices_differ = 0;

void check_pair(const Aig& a, const Aig& b, unsigned cuts) {
  const MergedPair pair = merge_pair(a, b, cuts);
  CHECK_OK(check_topological(pair.graph));
  check_map(a, pair.map_a, pair.graph);
  check_map(b, pair.map_b, pair.graph);
  CHECK(count_mismatches(a, pair.map_a, pair.graph) == 0);
  CHECK(count_mismatches(b, pair.map_b, pair.graph) == 0);

  const auto ta = tables(a);
  const auto tb = tables(b);
  const auto open = pair.open_outputs();
  std::vector<bool> is_open(a.num_pos(), false);
  bool open_equal = true;
  for (auto i : open) {
    is_open[i] = true;
    open_equal = open_equal && at(ta, a.pos[i]) == at(tb, b.pos[i]);
  }
  for (std::uint32_t i = 0; i < a.num_pos(); ++i) {
    CHECK(is_open[i] || at(ta, a.pos[i]) == at(tb, b.pos[i]));
  }
  g_closed += open.empty();
  if (open.empty()) return;

  for (unsigned k : {0u, 1u, 3u, kMaxSharedLevels}) {
    const Slices s = slice(pair, open, k);
    CHECK(s.a.num_pis == s.b.num_pis);
    CHECK(s.a.num_pos() == open.size() && s.b.num_pos() == open.size());
    for (const Aig* g : {&s.a, &s.b}) {
      const auto bytes = write_aiger(*g);
      CHECK_OK(bytes);
      if (bytes) CHECK_OK(parse_aiger(*bytes));
    }
    const auto equal = slices_equal(s);
    if (!equal) continue;
    // Equal slices must mean equal outputs, never the other way round...
    CHECK(!*equal || open_equal);
    // ...unless nothing was cut off.
    if (k == kMaxSharedLevels) CHECK(*equal == open_equal);
    ++(*equal ? g_slices_equal : g_slices_differ);
  }
}

}  // namespace

int main() {
  std::mt19937 rng(20261227);
  for (int round = 0; round < 60; ++round) {
    const Aig a = random_graph(rng, 5 + rng() % 60, 1 + rng() % 4);
    const Aig same = restructure(a, rng);
    Aig changed = same;
    changed.fanin0[changed.first_and() + rng() % changed.num_ands()] ^= 1;
    for (unsigned cuts : {0u, 1u, 8u}) {
      check_pair(a, a, cuts);
      check_pair(a, same, cuts);
      check_pair(a, changed, cuts);
    }
  }
  // Every outcome above has to occur, or the checks were empty.
  CHECK(g_closed > 0 && g_slices_equal > 0 && g_slices_differ > 0);

  // The self-check notices a wrong mapping.
  Aig g = Aig::with_inputs(2);
  g.add_po(g.add_and(2, 4));
  MergedPair pair = merge_pair(g, g, 8);
  pair.map_a[3] ^= 1;
  CHECK(count_mismatches(g, pair.map_a, pair.graph) > 0);

  return test::g_failures == 0 ? 0 : 1;
}
