#pragma once

#include "aig/aig.hpp"
#include "rwr/rwr.hpp"

namespace aig::gpu {

inline constexpr std::uint32_t kSelectionWaves = 3;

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

}  // namespace aig::gpu
