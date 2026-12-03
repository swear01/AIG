// Per-snapshot analysis (fanout, levels, depth) and 4-input cut enumeration
// for the first-phase `rewrite`.
//
// Cuts follow CULS-fast `CutEnumerate` (see docs/architecture.md, "Cut"):
// at most 8 cuts per node, at most 4 leaves each, leaves in increasing ID
// order, the trivial cut always kept in slot 0. All functions take a
// topological Aig (fanins below the node ID). Cut enumeration reads completed
// fanin cuts and writes the slots of one node at a time.
#pragma once

#include <array>
#include <cassert>
#include <cstdint>
#include <span>
#include <vector>

#include "aig/aig.hpp"

namespace aig {

class CpuExecutor;

inline constexpr std::uint32_t kMaxCutsPerNode = 8;
// SlotSet::used is a 64-bit slot mask and per-node counts are uint8_t.
static_assert(kMaxCutsPerNode >= 3 && kMaxCutsPerNode <= 64,
              "SlotSet::used holds one bit per slot (64 max)");
inline constexpr std::uint32_t kMaxCutLeaves = 4;

struct Analysis {
  // Fanout count of every node, counting PO references (a PO repeated k
  // times counts k times).
  std::vector<std::uint32_t> fanout;
  // PIs and the constant are 0; an AND is 1 + max of its fanin levels.
  std::vector<std::uint32_t> level;
  // ABC definition: a PO is 0, a node is 1 + the largest reverse level over
  // its fanouts (PO references count as 0). A node without fanout is 1.
  std::vector<std::uint32_t> rev_level;
  // level and depth equal aig::compute_levels() / aig::depth() (tested).
  // Largest level over PO-referenced nodes (0 without POs).
  std::uint32_t depth = 0;
};

// Fills `out` for the snapshot `g`, reusing its buffers.
void analyze(const Aig& g, Analysis& out);

struct CpuLayers {
  // ANDs grouped by forward level. Empty begin selects ID-order traversal;
  // nodes may still hold scratch data from the previous snapshot.
  std::vector<std::uint32_t> begin;
  std::vector<NodeId> nodes;
};

// Also prepares or clears the reusable layer schedule for this snapshot.
void analyze(const Aig& g, Analysis& out, CpuExecutor& executor, CpuLayers& layers);

struct Cut {
  std::array<NodeId, 4> leaves{};  // increasing; entries >= size are 0; the padding 0 is not a leaf (constants never appear as leaves)
  std::uint8_t size = 0;           // 0..4
  // 16-bit truth table over the four variables 0xAAAA, 0xCCCC, 0xF0F0,
  // 0xFF00 (leaf i is variable i). For size < 4 the unused variables are
  // don't-cares, i.e. the table is replicated over them.
  std::uint16_t truth = 0;
  // Eviction priority; the LOWEST value is evicted first, among cuts with
  // > 2 leaves, then 2 leaves, then fewer (the 1001 sentinel only orders the
  // < 2-leaf cuts, which are evicted last). Sum of leaf fanouts capped at 1000; a 4-leaf cut whose
  // leaves all have fanout 1 gets 1; a cut with fewer than 2 leaves gets 1001.
  std::uint16_t value = 0;
};

struct CutSet {
  std::vector<std::uint32_t> begin;  // size num_nodes() + 1
  std::vector<Cut> cuts;
  // The cuts of node n, at most 8. The index in this span is the "cut slot"
  // used for tie-breaking. Slot 0 is the trivial cut {n} for PIs and ANDs; the
  // constant node has one cut of size 0 (truth 0). An AND whose function does
  // not depend on any (or only one) node has a size 0 (or 1) cut besides the
  // trivial one.
  std::span<const Cut> of(NodeId n) const {
    assert(n + 1 < begin.size() && begin[n] <= begin[n + 1] &&
           begin[n + 1] <= cuts.size());
    return {cuts.data() + begin[n], cuts.data() + begin[n + 1]};
  }
};

// Enumerates the cuts of every node. `a` must be analyze(g) of the same g.
// Reuses the buffers of `out`.
void enumerate_cuts(const Aig& g, const Analysis& a, CutSet& out);
// The layer schedule must also come from analyze() of the same snapshot.
// A nonempty mask includes every required AND and its transitive AND fanins.
void enumerate_cuts(const Aig& g, const Analysis& a, CutSet& out,
                    CpuExecutor& executor, const CpuLayers& layers,
                    std::span<const std::uint8_t> required = {});

}  // namespace aig
