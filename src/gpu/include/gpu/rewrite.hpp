#pragma once

#include "gpu/evaluate.hpp"
#include "analysis/cpu_executor.hpp"
#include "rewrite/commit.hpp"
#include "rewrite/select.hpp"

namespace aig::gpu {

struct RoundStats {
  SelectStats select;
  CommitStats commit;
  std::uint32_t candidates = 0;
  std::uint64_t upload_ns = 0, analyze_ns = 0, cuts_ns = 0, eval_ns = 0;
  std::uint64_t select_ns = 0, total_ns = 0;
  std::size_t device_bytes = 0;  // retained buffers owned by this engine
};

// Cut enumeration and candidate evaluation share one device snapshot.
// Selection and commit use the existing host pipeline.
class RewriteEngine {
 public:
  explicit RewriteEngine(std::uint32_t threads = 1) : cpu_(threads) {}

  Result<Aig> round(const Aig& graph, std::uint32_t max_depth, RoundStats* stats = nullptr,
                    bool allow_zero_gain = false);

 private:
  DeviceAig graph_;
  DeviceAnalysis analysis_;
  DeviceCutSet cuts_;
  CandidateEvaluator evaluator_;
  CpuExecutor cpu_;
  Analysis host_analysis_;
  CpuLayers host_layers_;
  CutSet host_cuts_;
  std::vector<Candidate> candidates_;
  std::vector<std::uint32_t> chosen_;
  Selector selector_;
  Canonicalizer canon_;
};

}  // namespace aig::gpu
