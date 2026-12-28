#include <algorithm>
#include <random>
#include <vector>

#include "aig/dont_care.hpp"
#include "gpu/rewrite.hpp"
#include "refactor/factor.hpp"
#include "refactor/options.hpp"
#include "refactor/window.hpp"
#include "test_util.hpp"

namespace {

using namespace aig;

// Not a full cover, so ISOP takes the stack recurrence instead of the direct base case.
struct ReferenceCover : refactor_detail::sop::Cover {
  static constexpr bool kFull = false;
};
static_assert(!refactor_detail::sop::FullCover<ReferenceCover>);

// A custom cover follows the full stack recurrence used by SOP balancing.
// The direct base case must preserve its cube order, including don't-cares.
void check_isop_base() {
  using namespace refactor_detail::sop;
  const auto compare = [](Word on, Word allowed, unsigned vars, unsigned used = 0) {
    ReferenceCover reference;
    Cover direct;
    reference.size = direct.size = used;
    const auto expected = isop_word(on, allowed, vars, 0, reference);
    CHECK(isop_word(on, allowed, vars, 0, direct) == expected);
    CHECK(direct.size == reference.size);
    for (unsigned i = used; i < direct.size && i < reference.size && i < kMaxCubes; ++i)
      CHECK(direct.cubes[i] == reference.cubes[i]);
  };
  // The two branches require different rows, but each permits both.
  // The shared cube drops the split variable and keeps the incoming prefix.
  constexpr Word repeat_byte = 0x0101010101010101ULL;
  Cover shared;
  CHECK(isop_word(0x21 * repeat_byte, 0xb7 * repeat_byte, 3, 128, shared) ==
        0x33 * repeat_byte);
  CHECK(shared.size == 1 && shared.cubes[0] == (128u | 4u));
  // Only the low branch has work. Both empty returns must contribute zero.
  Cover low;
  CHECK(isop_word(0x0f * repeat_byte, 0x0f * repeat_byte, 3, 0, low) ==
        0x0f * repeat_byte);
  CHECK(low.size == 1 && low.cubes[0] == 16u);
  // XOR needs two cubes. Overflow on the second or first insertion.
  constexpr Word parity = 0x6666666666666666ULL;
  for (unsigned used : {kMaxCubes - 2, kMaxCubes - 1, kMaxCubes})
    compare(parity, parity, 2, used);
  // Every on/allowed interval over three variables, repeated through the word.
  for (unsigned on = 0; on < 256; ++on) {
    for (unsigned allowed = on; allowed < 256; ++allowed) {
      if (on & ~allowed) continue;
      constexpr Word repeat = 0x0101010101010101ULL;
      compare(on * repeat, allowed * repeat, 3);
    }
  }
  std::mt19937_64 rng(20261216);
  for (unsigned i = 0; i < 4096; ++i) {
    const Word on = rng();
    compare(on, i % 2 ? on : on | rng(), 6);
  }
}

// Expand (x & !y) & true under a third input. The constant must retain
// its own slot as the window grows from two leaves to three.
void check_window_growth() {
  using namespace refactor_detail;
  const Lit left[] = {0, 0, 0, 0, 2, 8, 10};
  const Lit right[] = {0, 0, 0, 0, 5, 1, 6};
  const std::uint32_t refs[] = {1, 1, 1, 1, 1, 1, 1};
  const std::uint32_t levels[] = {0, 0, 0, 0, 1, 2, 3};
  const View graph{left, right, refs, levels, nullptr, 4, 7};
  Window window;
  window.start(graph, 6);
  CHECK(window.find(6) == 0);
  CHECK(window.find(6 + 32) == window.n_nodes);  // Same filter bit as the root.
  std::uint64_t values[kMaxWindow + 1], truth;
  window.grow(graph, 2);
  Cone(graph, window).truth(window, &truth, values);
  CHECK(window.n_leaves == 2 && truth == 0x8888888888888888ULL);
  window.grow(graph, 3);
  Cone(graph, window).truth(window, &truth, values);
  CHECK(window.n_leaves == 3 && truth == 0x0808080808080808ULL);

  // Both pairs set bit zero. A collision still needs a full comparison.
  const auto miss = [](Lit, Lit) { return ~NodeId{0}; };
  Packed packed{};
  Workspace<kMaxWindow> ws;
  Builder builder(graph, window, miss, packed, 2, ws.levels, ws.remap);
  CHECK(builder.and_lit(2, 4) == 14);
  CHECK(builder.and_lit(3, 6) == 16);
  CHECK(builder.and_lit(4, 2) == 14);
  CHECK(builder.and_lit(6, 3) == 16);
  CHECK(packed.n_local == 2);
}

// Stop at the first factor so the first literal exposes the frequency
// winner, including ties and carries across the 127/128 boundary.
void check_divisor_order() {
  using namespace refactor_detail::sop;
  struct Probe {
    unsigned first = 0;
    Lit leaf(unsigned var, bool negated) {
      first = 2 * var + !negated;
      return kLitInvalid;
    }
    Lit and_lit(Lit, Lit) { return kLitInvalid; }
  };
  for (unsigned frequency : {127u, 128u, 129u, 255u}) {
    FactorScratch<> scratch;
    auto& cubes = scratch.cover.cubes;
    for (unsigned i = 0; i < 256; ++i) {
      cubes[i] = i < frequency ? 2u : 0u;
      for (unsigned var = 0; var < 8; ++var)
        cubes[i] |= (1u + ((i >> var) & 1u)) << (2 * var + 2);
    }
    sort_cubes(cubes, 256);
    Probe probe;
    Factor<Probe>(probe, scratch.cubes, scratch.joins).run(cubes, 256);
    CHECK(probe.first == (frequency < 128 ? 2u : 1u));
  }
}

// Compare every builder call, not just the Boolean result: reordering an AND can
// change which old nodes are reused or where a fixed budget runs out.
void check_factor_order() {
  using namespace refactor_detail::sop;
  struct Trace {
    std::vector<Lit> calls;
    Lit leaf(unsigned var, bool negated) { return 2 * (var + 1) + negated; }
    Lit and_lit(Lit a, Lit b) {
      calls.push_back(a);
      calls.push_back(b);
      return 32 + static_cast<Lit>(calls.size());
    }
  };
  std::mt19937_64 rng(5721);
  for (unsigned trial = 0; trial < 1024; ++trial) {
    Word on[4], allowed[4], result[4], words[9];
    for (unsigned i = 0; i < 4; ++i) {
      on[i] = rng();
      allowed[i] = trial % 2 ? on[i] : on[i] | rng();
    }
    FactorScratch<4> scratch;
    auto& cover = scratch.cover;
    isop_words(on, allowed, result, 8, 0, cover, words);
    CHECK(!cover.overflow());
    if (cover.overflow()) continue;
    auto sorted = cover;
    sort_cubes(sorted.cubes, sorted.size);
    Trace before, after;
    const auto run = [&](Trace& trace, Cover& input) {
      return Factor<Trace>(trace, scratch.cubes, scratch.joins).run(input.cubes, input.size);
    };
    const auto expected = run(before, sorted);
    CHECK(run(after, cover) == expected);
    CHECK(before.calls == after.calls);
  }
}

void check_cube_order() {
  using namespace refactor_detail::sop;
  std::mt19937 rng(4821);
  for (unsigned size = 0; size <= kMaxCubes; ++size) {
    std::vector<Cube> cubes(size);
    for (auto& cube : cubes) cube = rng() % 97;
    auto expected = cubes;
    std::sort(expected.begin(), expected.end());
    sort_cubes(cubes.data(), size);
    CHECK(cubes == expected);
  }
}

// Independent copies of (a & b) | (a & !b) must each reduce to a.
void refactor_batches(gpu::RewriteEngine& engine, unsigned copies) {
  Aig g = Aig::with_inputs(copies + 1);
  const auto a = g.pi_lit(0);
  for (unsigned i = 1; i <= copies; ++i) {
    const auto b = g.pi_lit(i);
    const auto lo = g.add_and(a, b);
    const auto hi = g.add_and(a, lit_not(b));
    g.add_po(lit_not(g.add_and(lit_not(lo), lit_not(hi))));
  }
  const auto summary = engine.refactor(&g, 2, kRefactorDefaultLeaves, false);
  CHECK_OK(summary);
  if (!summary) return;
  CHECK(summary->ands == 0);
  const auto current = engine.download();
  CHECK(current && current->pos == std::vector<Lit>(copies, a));
}

void refactor_snapshot(gpu::RewriteEngine& engine) {
  Aig g = Aig::with_inputs(6);
  const auto a = g.pi_lit(0), b = lit_not(g.pi_lit(1)), c = g.pi_lit(2);
  const auto d = g.pi_lit(3), e = g.pi_lit(4), f = lit_not(g.pi_lit(5));
  const auto ac = g.add_and(a, c), bd = g.add_and(b, d);
  const auto ae = g.add_and(a, e), bf = g.add_and(b, f);
  const auto left = g.add_and(ac, bd), right = g.add_and(ae, bf);
  const auto output = g.add_and(lit_not(left), lit_not(right));
  g.pos = {lit_not(output), output, lit_not(output), kLitFalse};
  auto original = canonicalize(g);
  CHECK_OK(original);
  if (!original) return;
  const auto bound = depth(*original);
  auto rewritten = engine.rewrite(&*original, bound, 1, false);
  CHECK_OK(rewritten);
  if (!rewritten) return;
  auto summary = engine.refactor(nullptr, bound, kRefactorDefaultLeaves, false);
  CHECK_OK(summary);
  if (!summary) return;
  CHECK(summary->ands < rewritten->ands);
  CHECK(summary->depth <= bound);
  auto current = engine.download();
  CHECK_OK(current);
  if (!current) return;
  CHECK(summary->ands == current->num_ands());
  CHECK(summary->depth == depth(*current));
  CHECK_OK(check_canonical(*current));
  CHECK(test::truth_tables(*current) == test::truth_tables(*original));
  auto canonical = canonicalize(*current);
  CHECK(canonical && *canonical == *current);

  CHECK_ERR(engine.refactor(nullptr, bound, kRefactorMaxLeaves + 1, false),
            ErrorCode::kInvalidGraph);
  CHECK_ERR(engine.refactor(nullptr, 0, kRefactorDefaultLeaves, false), ErrorCode::kInvalidGraph);
  auto preserved = engine.download();
  CHECK(preserved && *preserved == *current);

  CHECK_OK(engine.rewrite(nullptr, bound, 1, true));
  auto next = engine.download();
  CHECK(next && depth(*next) <= bound &&
        test::truth_tables(*next) == test::truth_tables(*original));
}

void equal_area_shorter_mux(gpu::RewriteEngine& engine) {
  Aig g = Aig::with_inputs(8);
  const auto late = g.add_and(g.add_and(g.pi_lit(0), g.pi_lit(1)), g.pi_lit(2));
  const auto mux = [&](Lit prev, unsigned input) {
    const auto select = g.pi_lit(input);
    const auto hold = g.add_and(lit_not(prev), lit_not(select));
    const auto load = g.add_and(select, g.pi_lit(input + 1));
    return g.add_and(lit_not(hold), lit_not(load));
  };
  const auto last = mux(mux(late, 3), 5);
  g.pos = {g.add_and(lit_not(last), lit_not(g.pi_lit(7))), late, late};
  auto original = canonicalize(g);
  CHECK_OK(original);
  if (!original) return;

  const auto before = depth(*original);
  const auto summary = engine.refactor(&*original, before + 1, 6, false);
  CHECK_OK(summary);
  if (!summary) return;
  CHECK(summary->ands == original->num_ands());
  CHECK(summary->depth + 1 == before);
  auto current = engine.download();
  CHECK(current && depth(*current) == summary->depth &&
        test::truth_tables(*current) == test::truth_tables(*original));
}

void wide_cut(gpu::RewriteEngine& engine) {
  // Each product uses seven inputs and they share two. Their 12-leaf
  // union uses all truth-table words supported by the refactor kernel.
  Aig g = Aig::with_inputs(kRefactorMaxLeaves);
  const auto a = g.pi_lit(0), b = g.pi_lit(1);
  const auto branch = [&](unsigned first) {
    const auto x = g.add_and(a, g.pi_lit(first));
    const auto y = g.add_and(b, g.pi_lit(first + 1));
    const auto z = g.add_and(g.pi_lit(first + 2), g.pi_lit(first + 3));
    const auto xy = g.add_and(x, y), tail = g.add_and(z, g.pi_lit(first + 4));
    return g.add_and(xy, tail);
  };
  const auto left = branch(2), right = branch(7);
  g.add_po(lit_not(g.add_and(lit_not(left), lit_not(right))));
  auto original = canonicalize(g);
  CHECK_OK(original);
  if (!original) return;
  const auto bound = depth(*original) + 1;
  auto summary = engine.refactor(&*original, bound, kRefactorMaxLeaves, false);
  CHECK_OK(summary);
  if (!summary) return;
  CHECK(summary->ands < original->num_ands());
  CHECK(summary->depth <= bound);
  auto current = engine.download();
  CHECK(current && test::truth_tables(*current) == test::truth_tables(*original));
}

void reuses_existing_product(gpu::RewriteEngine& engine) {
  // The root is x ? s : (s xnor a). Its off-set holds the product s & !a & !x, and both
  // steps of that product exist outside the removed cone, as do held and load.
  Aig g = Aig::with_inputs(3);
  const auto x = g.pi_lit(0), s = g.pi_lit(1), a = g.pi_lit(2);
  const auto pair = g.add_and(s, lit_not(a));
  const auto triple = g.add_and(pair, lit_not(x));
  const auto both = g.add_and(s, a), held = g.add_and(lit_not(s), lit_not(a));
  const auto differ = g.add_and(lit_not(both), lit_not(held));
  const auto low = g.add_and(differ, lit_not(x)), load = g.add_and(lit_not(s), x);
  g.pos = {g.add_and(lit_not(low), lit_not(load)), pair, triple, held, load};
  auto original = canonicalize(g);
  CHECK_OK(original);
  if (!original) return;

  const auto summary = engine.refactor(&*original, depth(*original), kRefactorDefaultLeaves, false);
  CHECK_OK(summary);
  if (!summary) return;
  CHECK(summary->ands + 1 == original->num_ands());
  auto current = engine.download();
  CHECK(current && test::truth_tables(*current) == test::truth_tables(*original));
  if (!current) return;
  // The new root is built on the existing three-literal product, which keeps its first step.
  const auto shared = lit_id(current->pos[2]);
  std::vector<bool> cone(current->num_nodes());
  cone[lit_id(current->pos[0])] = true;
  for (NodeId id = current->num_nodes(); id-- > current->first_and();) {
    if (!cone[id]) continue;
    cone[lit_id(current->fanin0[id])] = true;
    cone[lit_id(current->fanin1[id])] = true;
  }
  CHECK(shared != lit_id(current->pos[0]) && cone[shared] && cone[lit_id(current->pos[1])]);
}

// p = a & b implies q = a | b, so the cut {p, q} never takes p = 1, q = 0. Over that cut the
// root p & !q is one AND; with the unreachable row free it is the constant 0.
void dont_care_constant(gpu::RewriteEngine& engine) {
  Aig g = Aig::with_inputs(3);
  const auto a = g.pi_lit(0), b = g.pi_lit(1);
  const auto p = g.add_and(a, b);
  const auto q = lit_not(g.add_and(lit_not(a), lit_not(b)));
  const auto root = g.add_and(p, lit_not(q));
  g.pos = {g.add_and(root, g.pi_lit(2)), p, q};
  auto original = canonicalize(g);
  CHECK_OK(original);
  if (!original) return;
  const auto bound = depth(*original);
  auto exact = engine.refactor(&*original, bound, 2, false);
  CHECK_OK(exact);
  if (!exact) return;
  CHECK(exact->ands == original->num_ands());
  auto dc = engine.refactor(&*original, bound, 2, false, dc_detail::kDefaultSupport);
  CHECK_OK(dc);
  if (!dc) return;
  CHECK(dc->ands + 2 == original->num_ands());
  auto current = engine.download();
  CHECK(current && test::truth_tables(*current) == test::truth_tables(*original));
  CHECK_ERR(engine.refactor(nullptr, bound, 2, false, dc_detail::kMaxSupport + 1),
            ErrorCode::kInvalidGraph);
}

// Don't-care replacements change a root only on rows its cut leaves never take, so every
// output keeps its function.
void dont_care_random(gpu::RewriteEngine& engine) {
  std::mt19937_64 rng(11);
  unsigned smaller = 0;
  for (int trial = 0; trial < 40; ++trial) {
    const auto pis = static_cast<std::uint32_t>(6 + rng() % 9);
    auto original = canonicalize(test::random_aig(rng, pis, 150 + rng() % 250, 12));
    CHECK_OK(original);
    if (!original || original->num_ands() == 0) continue;
    const auto bound = depth(*original);
    const auto leaves = static_cast<unsigned>(4 + rng() % 9);
    const auto support = static_cast<unsigned>(
        dc_detail::kMinSupport + rng() % (dc_detail::kMaxSupport - dc_detail::kMinSupport + 1));
    auto summary = engine.refactor(&*original, bound, leaves, (trial & 1) != 0, support);
    CHECK_OK(summary);
    if (!summary) continue;
    CHECK(summary->depth <= bound);
    smaller += summary->ands < original->num_ands();
    auto current = engine.download();
    CHECK_OK(current);
    if (!current) continue;
    CHECK_OK(check_canonical(*current));
    CHECK(test::truth_tables(*current) == test::truth_tables(*original));
  }
  CHECK(smaller > 10);
}

}  // namespace

int main() {
  check_isop_base();
  check_cube_order();
  check_factor_order();
  check_divisor_order();
  check_window_growth();
  aig::gpu::RewriteEngine device;
  // The quarter-sized buffer leaves 65,537 roots for replay in the big
  // case. Also straddle the binning threshold with 65,535 and 65,538 ANDs.
  refactor_batches(device, 262149);
  refactor_batches(device, 21845);
  refactor_batches(device, 21846);
  refactor_snapshot(device);
  wide_cut(device);
  equal_area_shorter_mux(device);
  reuses_existing_product(device);
  dont_care_constant(device);
  dont_care_random(device);
  return aig::test::finish("test_gpu_refactor");
}
