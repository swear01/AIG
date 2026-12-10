// Satisfiability don't-cares of a cut (aig/dont_care.hpp) against exhaustive PI simulation:
// every leaf assignment some PI assignment produces must be a care row.
#include <algorithm>
#include <random>
#include <vector>

#include "aig/dont_care.hpp"
#include "test_util.hpp"

namespace {

using aig::Aig;
using aig::NodeId;

struct GraphView {
  const aig::Lit* fanin0;
  const aig::Lit* fanin1;
  const std::uint32_t* level;
  NodeId first_and;
  bool before(NodeId a, NodeId b) const { return a < b; }
};

bool bit(const std::vector<std::uint64_t>& t, std::uint64_t row) {
  return (t[row >> 6] >> (row & 63)) & 1u;
}

}  // namespace

int main() {
  std::mt19937_64 rng(7);
  int with_dc = 0, rows_freed = 0;
  for (int trial = 0; trial < 3000; ++trial) {
    const auto pis = static_cast<std::uint32_t>(3 + rng() % 9);
    const auto ands = static_cast<std::uint32_t>(10 + rng() % 120);
    const Aig g = aig::test::random_aig(rng, pis, ands, 1);
    std::vector<std::uint32_t> level(g.num_nodes(), 0);
    for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) {
      level[id] = 1 + std::max(level[aig::lit_id(g.fanin0[id])], level[aig::lit_id(g.fanin1[id])]);
    }
    // Every node's value under every PI assignment.
    const std::uint64_t rows = std::uint64_t{1} << pis;
    const std::uint64_t words = (rows + 63) / 64;
    std::vector<std::vector<std::uint64_t>> value(g.num_nodes(), std::vector<std::uint64_t>(words));
    for (std::uint64_t w = 0; w < words; ++w) {
      for (std::uint32_t i = 0; i < pis; ++i) {
        std::uint64_t word = 0;
        for (std::uint64_t b = 0; b < 64; ++b)
          if (((w * 64 + b) >> i) & 1u) word |= std::uint64_t{1} << b;
        value[i + 1][w] = word;
      }
      const auto lit = [&](aig::Lit l) {
        const auto v = value[aig::lit_id(l)][w];
        return aig::lit_is_complement(l) ? ~v : v;
      };
      for (NodeId id = g.first_and(); id < g.num_nodes(); ++id)
        value[id][w] = lit(g.fanin0[id]) & lit(g.fanin1[id]);
    }
    const auto n = static_cast<unsigned>(2 + rng() % (aig::dc_detail::kMaxCut - 1));
    std::vector<NodeId> cut;
    for (int attempt = 0; attempt < 100 && cut.size() < n; ++attempt) {
      const auto id = static_cast<NodeId>(1 + rng() % (g.num_nodes() - 1));
      if (std::find(cut.begin(), cut.end(), id) == cut.end()) cut.push_back(id);
    }
    const auto size = static_cast<unsigned>(cut.size());
    const auto support = static_cast<unsigned>(
        aig::dc_detail::kMinSupport +
        rng() % (aig::dc_detail::kMaxSupport - aig::dc_detail::kMinSupport + 1));
    const GraphView view{g.fanin0.data(), g.fanin1.data(), level.data(), g.first_and()};
    std::vector<std::uint64_t> care(std::size_t{1} << (aig::dc_detail::kMaxCut - 6));
    aig::dc_detail::SupportScratch scratch;
    if (!aig::dc_detail::satisfiable_rows(view, cut.data(), size, support, care.data(), scratch))
      continue;
    ++with_dc;
    const unsigned cut_rows = 1u << size;
    for (unsigned r = 0; r < std::max(cut_rows, 64u); ++r) {
      // Rows below six leaves repeat across the word like a truth table.
      if (r >= cut_rows) {
        CHECK(bit(care, r) == bit(care, r % cut_rows));
        continue;
      }
      rows_freed += !bit(care, r);
    }
    for (std::uint64_t row = 0; row < rows; ++row) {
      unsigned index = 0;
      for (unsigned i = 0; i < size; ++i) index |= unsigned(bit(value[cut[i]], row)) << i;
      CHECK(bit(care, index));
    }
  }
  // The random cuts must exercise the don't-care path, not only the early exits.
  CHECK(with_dc > 100);
  CHECK(rows_freed > 1000);
  return aig::test::finish("dont_care");
}
