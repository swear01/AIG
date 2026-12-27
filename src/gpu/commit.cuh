#pragma once

#include "gpu/rewrite.hpp"
#include "selection.cuh"

namespace aig::gpu::detail {

struct CommitResult {
  std::uint32_t nodes = 0;
  std::uint32_t depth = 0;
  std::uint32_t unresolved = 0;
  std::uint32_t candidates = 0;
  std::uint32_t winners = 0;
  std::uint32_t committed = 0;
  std::uint32_t dropped = 0;
  std::uint32_t overflow = 0;
  std::int64_t gain = 0;
  bool has_info = false;  // the follow-up words describe the new graph
  bool ranked = false;  // built without an order and numbered by ranked level
};

enum class DepthRetry { none, prune, budget, non_deepening };

// A balance tree with more leaves is wide: its leaves are found by linking its nodes to the
// root instead of one walk, and the rebuild sorts them in device memory.
inline constexpr std::uint32_t kLocalBalanceLeaves = 64;

struct BalanceView {
  const Lit* parents = nullptr;
  const std::uint32_t* offsets = nullptr;
  // A root's leaves become scratch for its own tree once they are resolved, so a plan is
  // rebuilt once per collection of its leaves.
  Lit* leaves = nullptr;
  Lit* work = nullptr;
  NodeId* tree = nullptr;  // per AND the root of its tree while leaves are collected; or null
  bool prefer_sharing = false;
};

// One word per node of a committed graph, for the first follow-up round.
inline constexpr std::uint32_t kInfoSame = 1;    // an old node was rebuilt as this node
inline constexpr std::uint32_t kInfoCarry = 2;   // that old node had a candidate and kept its place
inline constexpr std::uint32_t kInfoTarget = 4;  // a replaced root now stands for this node
inline constexpr unsigned kInfoFanoutShift = 8;  // the fanout of the old node
// These two values stand for a fanout that did not change, and for several old nodes
// that became one.
inline constexpr std::uint32_t kInfoFanoutSame = 0xffffffu;
inline constexpr std::uint32_t kInfoFanoutMerged = 0xfffffeu;

#ifdef __CUDACC__
// Several old nodes can name the same new one.
__device__ inline void add_info(std::uint32_t* word, std::uint32_t value) {
  for (auto seen = *word;;) {
    auto next = seen | value;
    if (seen & value & kInfoSame)
      next = (next & ((1u << kInfoFanoutShift) - 1)) | (kInfoFanoutMerged << kInfoFanoutShift);
    const auto prior = atomicCAS(word, seen, next);
    if (prior == seen) return;
    seen = prior;
  }
}
#endif

// Asks the commit for one word per node of the new graph. `found` has
// one byte per old node, set where the evaluation found a candidate.
struct FollowupInfo {
  WordBuffer* storage = nullptr;
  const std::uint8_t* found = nullptr;
};

// `root_order`: number the new ANDs by (level, lowest old node rebuilt as it) rather than
// by allocation, so that the IDs do not depend on which thread got there first. Only for
// selections whose records add no ANDs (fraig), where every new AND is some old node's image.
Status commit_device(AigView graph, AnalysisView analysis, SelectedView selection,
                     std::uint32_t old_depth, std::uint32_t max_depth, DepthRetry retry,
                     WordBuffer& scratch, WordBuffer& scan, WordBuffer& output, AigView& view,
                     CommitResult& result, RankedCommit* ranked = nullptr,
                     const BalanceView* balance = nullptr,
                     FollowupInfo followup = {}, bool root_order = false);

}  // namespace aig::gpu::detail
