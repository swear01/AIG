#pragma once

#include "aig/aig.hpp"
#include "analysis/analysis.hpp"
#include "rwr/rwr.hpp"

namespace aig::gpu {

inline constexpr std::uint32_t kSelectionWaves = 3;
inline constexpr std::uint32_t kMffcCap = 48;
inline constexpr std::uint32_t kMaxProtected = kMaxCutLeaves + rwr::kMaxSubgraphNodes;

struct Match {
  NodeId root;
  std::int32_t gain;
  std::uint32_t level;
  std::uint32_t slot;
  std::uint32_t sub;
};

// IDs below node_count reference the old graph. Higher IDs index this record's
// local ANDs starting at node_count.
struct ReplacementRecord {
  Match match;
  Lit output;
  std::uint32_t and_count;
  Lit ands[2 * rwr::kMaxSubgraphNodes];
};
static_assert(sizeof(ReplacementRecord) % sizeof(std::uint32_t) == 0);

struct PackedCandidate {
  ReplacementRecord replacement;
  std::uint32_t own_count, prot_count;
  NodeId own[kMffcCap];
  NodeId prot[kMaxProtected];
};
static_assert(sizeof(PackedCandidate) % sizeof(std::uint32_t) == 0);

}  // namespace aig::gpu
