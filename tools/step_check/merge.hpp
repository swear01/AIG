// Exact merging of two versions of one circuit, for step_check.sh.
//
// Both graphs are added to one merged graph in which equal logic gets the same literal. Two
// ANDs become one node when
//   - they are the same product: the sets of literals below them, expanded through every
//     uncomplemented AND, are equal; or
//   - with cuts, they have the same truth table over the same at most 4 merged nodes. Tables
//     that are complements also match; one AND then maps to the complemented literal.
// Hashes only find the candidates; sets and tables are compared in full, so outputs with the
// same literal are proved equal. Different literals prove nothing.
//
// Every AND stores its whole literal set, so a chain of n uncomplemented ANDs takes O(n^2)
// memory. Circuits stay far from that (12 literals per merged AND on a 16M-AND graph); a single
// product of hundreds of thousands of literals would not fit.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "aig/aig.hpp"

namespace aig::step_check {

struct MergedPair {
  Aig graph;                      // the merged nodes; its own output list is empty
  std::vector<Lit> map_a, map_b;  // node of A or B -> literal in graph
  std::vector<Lit> pos_a, pos_b;  // outputs of A and B as literals in graph

  // Outputs whose two literals differ.
  std::vector<std::uint32_t> open_outputs() const;
};

// Requires topological graphs with the same number of inputs and of outputs.
// cuts_per_node = 0 merges by literal sets only. Throws std::length_error when the pair is
// too large for 32-bit ids.
MergedPair merge_pair(const Aig& a, const Aig& b, unsigned cuts_per_node);

// Simulates random patterns on `source` and on `merged` and counts the nodes of `source` that
// differ from the literal they map to. Anything but 0 is a bug in the merging.
std::size_t count_mismatches(const Aig& source, const std::vector<Lit>& map, const Aig& merged);

// The logic below the open outputs, one graph per side, with the same inputs in the same order.
// Logic that only one side uses is kept, and so are k levels of shared logic below it. Shared
// nodes further down become free inputs. A free input takes every value the node can take, so
// equivalent slices prove the open outputs equal; slices that differ prove nothing.
struct Slices {
  Aig a, b;
};
inline constexpr unsigned kMaxSharedLevels = 250;
// Requires k <= kMaxSharedLevels.
Slices slice(const MergedPair& pair, const std::vector<std::uint32_t>& open, unsigned k);

}  // namespace aig::step_check
