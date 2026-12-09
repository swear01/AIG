// Candidate evaluation for `rewrite` (docs/architecture.md, 第一階段 子圖庫 /
// Gain / 深度). Each root uses the ABC NPN library and, in -z mode,
// reuse-based product factoring. The best depth-feasible replacement per
// root is returned as a Candidate.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "aig/aig.hpp"
#include "aig/canon.hpp"
#include "analysis/analysis.hpp"

namespace aig {

// One rewrite candidate for a single root.
struct Candidate {
  NodeId root = 0;
  std::int32_t gain = 0;          // MFFC size - new nodes; > 0 unless zero_gain
  std::uint32_t new_level = 0;    // level of the new root from snapshot levels
  std::uint8_t cut_slot = 0;      // CutSet::of(root) index, or kProductFactoringSlot
  std::uint16_t subgraph = 0;     // subgraph number for NPN candidates
  Replacement rep;                // roots = {root}
  std::vector<NodeId> own;        // deleted nodes incl. root, ascending
  std::vector<NodeId> prot;       // cut leaves + reused old nodes, ascending
  // Other winners may not protect the root either: it changes function off its care set.
  bool exclusive_root = false;

  NodeId shared_root() const { return exclusive_root ? ~NodeId{0} : root; }
};

// Diagnostic counters of one evaluate() call.
struct EvalStats {
  std::uint64_t roots = 0;                    // AND roots examined
  std::uint64_t cuts_seen = 0;                // cuts of those roots
  std::uint64_t skipped_trivial_cut = 0;
  std::uint64_t skipped_fanout1_leaves = 0;   // > 2 leaves with fanout 1
  std::uint64_t skipped_mffc_cap_small_cut = 0;  // MFFC > 48, cut has 0/1 leaves
  std::uint64_t skipped_mffc_cap = 0;         // MFFC > 48, cut has 2..4 leaves
  std::uint64_t skipped_no_subgraph = 0;      // class without subgraphs
  std::uint64_t subgraphs_tried = 0;
  std::uint64_t discarded_root_hit = 0;       // structure hit the root itself
  std::uint64_t rejected_gain = 0;            // gain <= 0
  std::uint64_t pruned_not_better = 0;        // cannot beat the current best
  std::uint64_t rejected_depth = 0;           // new level > required level
  std::uint64_t hash_lookups = 0;
  std::uint64_t reused_nodes = 0;             // hits counted as free reuse
  std::uint64_t candidates = 0;
  std::uint64_t total_gain = 0;

  EvalStats& operator+=(const EvalStats& other);
};

// Appends at most one candidate per root with gain > 0 (gain >= 0 if `zero_gain`), ordered by root ID.
// `max_depth` is the global level bound D; a new root level above
// new_level + rev_level(root) > D + 1 is rejected (compare in 64 bits or by
// addition, never as an unsigned subtraction). `out` is cleared first.
void evaluate(const Aig& g, const Analysis& a, const CutSet& cuts,
              std::uint32_t max_depth, std::vector<Candidate>& out,
              EvalStats& st, bool zero_gain = false);
// Large root ranges are evaluated in parallel using the supplied executor.
void evaluate(const Aig& g, const Analysis& a, const CutSet& cuts,
              std::uint32_t max_depth, std::vector<Candidate>& out,
              EvalStats& st, CpuExecutor& cpu, bool zero_gain = false,
              std::span<const std::uint8_t> active = {});

}  // namespace aig
