#pragma once

#include "eval/candidate.hpp"
#include "gpu/analysis.hpp"

namespace aig::gpu {

// Owns the uploaded NPN library and reusable scratch. Calls use a single
// device, with the same stream as the analysis and cut enumeration.
class CandidateEvaluator {
 public:
  // Replaces out on success with at most one candidate per AND.
  Status run(const DeviceAig& graph, const DeviceAnalysis& analysis, const DeviceCutSet& cuts,
             std::uint32_t max_depth, std::vector<Candidate>& out, bool allow_zero_gain = false,
             cudaStream_t stream = nullptr);

  std::size_t bytes() const {
    return library_.bytes() + hash_.bytes() + winners_.bytes() + results_.bytes();
  }

 private:
  detail::WordBuffer library_, hash_, winners_, results_;
  std::uint32_t library_graphs_ = 0;
};

}  // namespace aig::gpu
