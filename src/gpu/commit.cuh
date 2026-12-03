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
};

enum class DepthRetry { none, prune, budget, non_deepening };

Status commit_device(AigView graph, AnalysisView analysis, SelectedView selection,
                     std::uint32_t old_depth, std::uint32_t max_depth, DepthRetry retry,
                     WordBuffer& scratch, WordBuffer& scan, WordBuffer& output, AigView& view,
                     CommitResult& result, HostCommit* host = nullptr,
                     bool prefer_parallel = false,
                     bool track_changes = false);

}  // namespace aig::gpu::detail
