#include <algorithm>

#include "analysis/analysis.hpp"
#include "analysis/cpu_executor.hpp"
#include "test_util.hpp"

using namespace aig;

namespace {
// Balanced 8-input AND tree; POs: 15, 15, 13, 14 (duplicate PO on the root).
Aig tree8() {
  Aig g = Aig::with_inputs(8);
  const Lit n9 = g.add_and(2, 4), n10 = g.add_and(6, 8), n11 = g.add_and(10, 12),
            n12 = g.add_and(14, 16);
  const Lit n13 = g.add_and(n9, n10), n14 = g.add_and(n11, n12);
  const Lit n15 = g.add_and(n13, n14);
  g.add_po(n15);
  g.add_po(n15);
  g.add_po(n13);
  g.add_po(n14);
  return g;
}
}  // namespace

int main() {
  {
    Aig g = tree8();
    Analysis a;
    analyze(g, a);
    CHECK(a.depth == 3);
    CHECK(a.fanout[0] == 0);
    for (NodeId i = 1; i <= 8; ++i) CHECK(a.fanout[i] == 1);
    for (NodeId i = 9; i <= 12; ++i) CHECK(a.fanout[i] == 1);
    CHECK(a.fanout[13] == 2 && a.fanout[14] == 2);
    CHECK(a.fanout[15] == 2);  // two PO references
    CHECK(a.level[0] == 0 && a.level[1] == 0 && a.level[9] == 1 &&
          a.level[13] == 2 && a.level[15] == 3);
    CHECK(a.rev_level[15] == 1);
    CHECK(a.rev_level[13] == 2 && a.rev_level[14] == 2);
    CHECK(a.rev_level[9] == 3 && a.rev_level[12] == 3);
    CHECK(a.rev_level[1] == 4 && a.rev_level[8] == 4);
    CHECK(a.rev_level[0] == 1);  // no fanout
    CHECK(a.level == compute_levels(g) && a.depth == aig::depth(g));
  }
  {
    // Constant PO and PI PO; buffers are reused across calls of other sizes.
    Aig g = Aig::with_inputs(2);
    g.add_po(kLitTrue);
    g.add_po(2);
    Analysis a;
    analyze(g, a);
    CHECK(a.depth == 0 && a.fanout[0] == 1 && a.fanout[1] == 1 && a.fanout[2] == 0);
    CHECK(a.rev_level[1] == 1 && a.rev_level[2] == 1);
    Aig h = tree8();
    analyze(h, a);
    CHECK(a.fanout.size() == 16 && a.depth == 3);
    analyze(g, a);
    CHECK(a.fanout.size() == 3 && a.level.size() == 3 && a.rev_level.size() == 3);
    CHECK(a.depth == 0 && a.fanout[0] == 1 && a.fanout[2] == 0);
  }
  {
    // Chain with a dangling AND and a side branch: levels vs reverse levels.
    Aig g = Aig::with_inputs(3);
    const Lit x = g.add_and(2, 4);           // 4: level 1
    const Lit y = g.add_and(x, 6);           // 5: level 2
    g.add_and(x, lit_not(6));                // 6: dangling
    g.add_po(lit_not(y));
    Analysis a;
    analyze(g, a);
    CHECK(a.depth == 2);
    CHECK(a.fanout[4] == 2 && a.fanout[5] == 1 && a.fanout[6] == 0);
    CHECK(a.rev_level[5] == 1 && a.rev_level[6] == 1 && a.rev_level[4] == 2);
    CHECK(a.rev_level[1] == 3 && a.rev_level[3] == 2);
  }
  {
    // Same-layer branches update a shared fanin. The longest branch is dangling.
    constexpr std::uint32_t width = 4096;
    Aig g = Aig::with_inputs(width + 2);
    const Lit shared = g.add_and(g.pi_lit(0), g.pi_lit(1));
    const Lit first = g.add_and(shared, g.pi_lit(2));
    for (std::uint32_t i = 1; i < width; ++i) g.add_and(shared, g.pi_lit(i + 2));
    const Lit tail = g.add_and(first, lit_not(g.pi_lit(3)));
    const Lit end = g.add_and(tail, g.pi_lit(4));
    g.add_po(first);
    g.add_po(first);

    Analysis a;
    CutSet cuts;
    CpuExecutor executor(4);
    CpuLayers layers;
    analyze(g, a, executor, layers);
    CHECK(a.depth == 2 && a.level[lit_id(end)] == 4);
    CHECK(a.fanout[lit_id(shared)] == width && a.fanout[lit_id(first)] == 3);
    CHECK(a.rev_level[lit_id(shared)] == 4 && a.rev_level[lit_id(first)] == 3);
    CHECK(a.rev_level[lit_id(tail)] == 2 && a.rev_level[lit_id(end)] == 1);
    enumerate_cuts(g, a, cuts, executor, layers);
    CHECK(std::ranges::any_of(cuts.of(lit_id(first)), [](const Cut& cut) {
      return cut.size == 3 && cut.leaves == std::array<NodeId, 4>{1, 2, 3, 0} &&
             cut.truth == 0x8080;
    }));

    Lit deep = end;
    for (std::uint32_t i = 0; i < width + 8; ++i) deep = g.add_and(deep, g.pi_lit(0));
    analyze(g, a, executor, layers);
    CHECK(a.depth == 2 && a.level[lit_id(deep)] == width + 12);
    CHECK(a.rev_level[lit_id(shared)] == width + 12);

    g = tree8();
    analyze(g, a, executor, layers);
    enumerate_cuts(g, a, cuts, executor, layers);
    CHECK(a.depth == 3 && a.rev_level[1] == 4);
    CHECK(cuts.of(15).front().leaves[0] == 15);
  }
  return aig::test::finish("test_analysis");
}
