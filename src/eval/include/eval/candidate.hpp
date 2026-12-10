// The host form of one rewrite candidate (docs/architecture.md, 第一階段). The GPU passes
// unpack their device candidates into it when a caller asks for them.
#pragma once

#include <cstdint>
#include <vector>

#include "aig/aig.hpp"
#include "aig/canon.hpp"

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

}  // namespace aig
