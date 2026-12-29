#include <stdexcept>

#include "search/workspace.hpp"

int main() {
  using namespace aig;
  Aig chain = Aig::with_inputs(10);
  Lit x = chain.pi_lit(0);
  for (unsigned i = 1; i < chain.num_pis; ++i) x = chain.add_and(x, chain.pi_lit(i));
  chain.add_po(x);
  search::Workspace w(chain, 17);
  if (w.loaded() || w.save() != chain) return 1;
  search::Front front;
  if (!w.keep(front) || w.loaded()) return 2;
  const auto kept = w.work();
  search::Engine direct(17, chain, {});
  for (int round = 0; round < 2; ++round) {
    bool changed = false;
    for (int i = 0; i < 25; ++i) changed |= direct.shrink(9, 1);
    if (w.shrink(9, 25, 1) != changed || !w.loaded() || w.save() != direct.save() ||
        w.work() != kept + direct.clock()) return 3;
    w.load(w.save());
    if (!w.loaded()) return 4;
  }
  // Load a different graph of the same function. Keep the sampled patterns and RNG.
  Aig reversed = Aig::with_inputs(10);
  x = reversed.pi_lit(9);
  for (int i = 8; i >= 0; --i) x = reversed.add_and(x, reversed.pi_lit(i));
  reversed.add_po(x);
  w.load(reversed);
  if (w.loaded() || w.save() != reversed) return 5;
  direct.load(reversed);
  direct.deepen(8, 1);
  if (w.deepen(8, 1, 1) != (direct.depth() <= 8) || w.save() != direct.save()) return 6;
  w.shake(3);
  direct.shake(3);
  if (!w.loaded() || w.save() != direct.save() || !search::equivalent(chain, w.save())) return 17;
  try {
    w.shake(-1);
    return 18;
  } catch (const std::invalid_argument&) {
    if (w.save() != direct.save()) return 19;
  }
  const auto held = w.save();
  reversed.pos[0] ^= 1;
  try {
    w.load(reversed);
    return 7;
  } catch (const std::invalid_argument&) {
    if (w.save() != held) return 8;
  }
  int checks = 0;
  try {
    w.shrink(9, 100, 0, 0, {[&] { return ++checks == 3; }});
    return 9;
  } catch (const cpu::Interrupted&) {
    if (!w.loaded() || !search::equivalent(w.save(), chain)) return 10;
  }
  Aig wire = Aig::with_inputs(1);
  wire.add_po(wire.pi_lit(0));
  search::Workspace trivial(wire, 1);
  checks = 0;
  if (trivial.shrink(0, 100, 0, 3, {[&] { return ++checks > 3; }}) || checks != 3) return 11;
  if (!trivial.deepen(0, 1, 1) || trivial.save() != wire) return 12;
  search::Starts starts{{9, chain}};
  std::map<int, double> spent;
  const auto before_pick = w.save();
  const auto selected = w.pick(front, starts, spent, 9);
  if (!search::equivalent(selected.net, chain) || w.save() != before_pick) return 13;

  // Returning from an uphill step to the previous best is not a new best.
  std::mt19937_64 rng(1);
  Aig tree = Aig::with_inputs(8);
  for (unsigned i = 0; i < 64; ++i) {
    const Lit a = rng() % (2 * tree.num_nodes() - 2) + 2;
    const Lit b = rng() % (2 * tree.num_nodes() - 2) + 2;
    const Lit gate = tree.add_and(a, b);
    if (i % 4 == 3) tree.add_po(gate);
  }
  search::Workspace uphill(tree, 1);
  search::Engine expected(1, tree, {});
  int best = expected.area(), misses = 0;
  for (int i = 0; i < 100 && misses < 8; ++i) {
    expected.shrink(12, 2);
    if (expected.area() < best) {
      best = expected.area();
      misses = 0;
    } else {
      ++misses;
    }
  }
  uphill.shrink(12, 100, 2, 8);
  if (uphill.work() != expected.clock() || uphill.save() != expected.save()) return 14;

  // Two outputs implement (a & b) & c and a & (b & c). Both roots are
  // observable; merging them also makes one of the inner gates unused.
  Aig dup = Aig::with_inputs(3);
  const auto ab = dup.add_and(2, 4);
  const auto bc = dup.add_and(4, 6);
  dup.add_po(dup.add_and(6, ab));
  dup.add_po(dup.add_and(2, bc));
  search::Workspace duplicates(dup, 1);
  search::Front compact;
  if (!duplicates.keep(compact) || compact.at(2).num_ands() != 2 ||
      !search::equivalent(dup, compact.at(2)) || duplicates.loaded() ||
      duplicates.save() != dup || !duplicates.work() || duplicates.rejected_passes()) return 15;
  duplicates.shrink(2, 1);
  const auto active = duplicates.save();
  search::Front edited;
  if (!duplicates.keep(edited) || !duplicates.loaded() || duplicates.save() != active ||
      !search::equivalent(dup, edited.begin()->second)) return 16;
}
