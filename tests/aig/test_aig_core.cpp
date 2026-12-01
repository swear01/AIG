// Literal helpers and structural checks of the SoA representation.
#include "aig/aig.hpp"
#include "test_util.hpp"

using namespace aig;
using aig::test::finish;

int main() {
  static_assert(make_lit(5) == 10 && make_lit(5, true) == 11);
  static_assert(lit_id(11) == 5 && lit_is_complement(11) && !lit_is_complement(10));
  static_assert(lit_not(kLitFalse) == kLitTrue && lit_regular(11) == 10);
  static_assert(lit_not_cond(10, true) == 11 && lit_not_cond(10, false) == 10);
  static_assert(make_lit(kMaxNodeId - 1, true) < kLitInvalid);

  // Empty graph: constant only.
  {
    Aig g;
    CHECK(g.num_nodes() == 1 && g.num_ands() == 0 && g.num_pos() == 0);
    CHECK_OK(check_topological(g));
    CHECK_OK(check_canonical(g));
    CHECK(depth(g) == 0);
  }
  // a & b, !(a & b), duplicated PO, constant PO.
  {
    Aig g = Aig::with_inputs(2);
    const Lit x = g.add_and(g.pi_lit(0), g.pi_lit(1));
    g.add_po(x);
    g.add_po(lit_not(x));
    g.add_po(x);
    g.add_po(kLitTrue);
    CHECK(g.is_const(0) && g.is_pi(1) && g.is_pi(2) && g.is_and(3) && !g.is_and(4));
    CHECK(g.num_ands() == 1 && g.first_and() == 3);
    CHECK_OK(check_topological(g));
    CHECK_OK(check_canonical(g));
    CHECK(depth(g) == 1);
    const Lit y = g.add_and(x, g.pi_lit(0));
    g.add_po(y);
    CHECK(depth(g) == 2);
    CHECK(compute_levels(g)[lit_id(y)] == 2);
  }
  // check_topological failures.
  {
    Aig g = Aig::with_inputs(1);
    g.add_and(make_lit(2), make_lit(1));  // fanin not below node 2
    CHECK(check_topological(g).error().code == ErrorCode::kInvalidGraph);
  }
  {
    Aig g = Aig::with_inputs(1);
    g.add_po(make_lit(2));
    CHECK(!check_topological(g));
  }
  {
    Aig g = Aig::with_inputs(1);
    g.fanin1.push_back(0);
    CHECK(!check_topological(g));
  }
  {
    Aig g = Aig::with_inputs(1);
    g.fanin0[1] = 2;  // PI with a fanin
    CHECK(!check_topological(g));
  }
  // check_canonical failures.
  {
    auto bad = [](auto build) {
      Aig g = Aig::with_inputs(2);
      build(g);
      return !check_canonical(g) && check_topological(g);
    };
    CHECK(bad([](Aig& g) { g.add_po(g.add_and(4, 2)); }));         // unordered
    CHECK(bad([](Aig& g) { g.add_po(g.add_and(0, 2)); }));         // constant
    CHECK(bad([](Aig& g) { g.add_po(g.add_and(2, 3)); }));         // x & !x
    CHECK(bad([](Aig& g) { g.add_po(g.add_and(2, 2)); }));         // x & x
    CHECK(bad([](Aig& g) { g.add_and(2, 4); }));                   // dangling
    CHECK(bad([](Aig& g) {
      g.add_po(g.add_and(2, 4));
      g.add_po(g.add_and(2, 4));                                    // duplicate
    }));
  }
  return finish("test_aig_core");
}
