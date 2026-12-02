#pragma once

#include <optional>

#include "gpu/evaluate.hpp"
#include "analysis/cpu_executor.hpp"
#include "rewrite/rewrite.hpp"

namespace aig::gpu {

struct RoundStats {
  SelectStats select;
  CommitStats commit;
  std::uint32_t candidates = 0;
  std::uint64_t upload_ns = 0, analyze_ns = 0, cuts_ns = 0, eval_ns = 0;
  std::uint64_t select_ns = 0, total_ns = 0;
  std::size_t device_bytes = 0;  // buffers retained after a device round
};

// Evaluation and selection share one device snapshot. Commit runs on the host.
class RewriteEngine {
 public:
  explicit RewriteEngine(std::uint32_t threads = 1, std::uint32_t min_gpu_ands = 1024)
      : cpu_(threads), min_gpu_ands_(min_gpu_ands) {}

  Result<Aig> round(const Aig& graph, std::uint32_t max_depth, RoundStats* stats = nullptr,
                    bool allow_zero_gain = false);

 private:
  DeviceAig graph_;
  DeviceAnalysis analysis_;
  DeviceCutSet cuts_;
  CandidateEvaluator evaluator_;
  CpuExecutor cpu_;
  std::uint32_t min_gpu_ands_;
  std::optional<aig::RewriteEngine> small_graph_;
  Analysis host_analysis_;
  CpuLayers host_layers_;
  CutSet host_cuts_;
  std::vector<Candidate> candidates_;
  std::vector<std::uint32_t> chosen_;
  Canonicalizer canon_;
};

}  // namespace aig::gpu
