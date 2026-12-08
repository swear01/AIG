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
  bool has_frontier = false;
  bool ranked = false;  // built without an order and numbered by ranked level
};

enum class DepthRetry { none, prune, budget, non_deepening };

struct BalanceView {
  const Lit* parents = nullptr;
  const std::uint32_t* offsets = nullptr;
  // A root's leaves become scratch for its own tree once they are resolved, so a plan is
  // rebuilt once per collection of its leaves.
  Lit* leaves = nullptr;
  Lit* work = nullptr;
  bool prefer_sharing = false;
};

struct DeviceFrontier {
  WordBuffer* storage = nullptr;
  bool require_sharing = false;
};

Status commit_device(AigView graph, AnalysisView analysis, SelectedView selection,
                     std::uint32_t old_depth, std::uint32_t max_depth, DepthRetry retry,
                     WordBuffer& scratch, WordBuffer& scan, WordBuffer& output, AigView& view,
                     CommitResult& result, RankedCommit* ranked = nullptr,
                     const BalanceView* balance = nullptr,
                     DeviceFrontier device_frontier = {});

}  // namespace aig::gpu::detail
