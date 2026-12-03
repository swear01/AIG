#pragma once

#include "eval/candidate.hpp"
#include "gpu/analysis.hpp"

namespace aig::gpu {

struct SelectionStats {
  std::uint32_t candidates = 0;
  std::uint32_t rounds = 0;
  std::uint64_t time_ns = 0;
};

struct ReplacementRecord;

struct SelectedView {
  const std::uint32_t* candidate_count = nullptr;
  const std::uint32_t* count = nullptr;
  const ReplacementRecord* records = nullptr;
  const std::uint32_t* winner_by_root = nullptr;  // record index + 1, or zero
};

// Owns the uploaded NPN library and scratch shared by rewrite and refactor. Calls use a single
// device, with the same stream as the analysis and cut enumeration.
class CandidateEvaluator {
 public:
  // Replaces out on success with at most one candidate per AND.
  Status run(const DeviceAig& graph, const DeviceAnalysis& analysis, const DeviceCutSet& cuts,
             std::uint32_t max_depth, std::vector<Candidate>& out, bool allow_zero_gain = false,
             cudaStream_t stream = nullptr);

  // Selects compatible winners on the device and returns only their replacements.
  Status run_selected(const DeviceAig& graph, const DeviceAnalysis& analysis,
                      const DeviceCutSet& cuts, std::uint32_t max_depth,
                      std::vector<Candidate>& out, SelectionStats& stats,
                      bool allow_zero_gain = false, cudaStream_t stream = nullptr);

  // Enqueues evaluation and selection without reading intermediate results.
  // The view borrows evaluator storage until the next run or destruction.
  Status run_device(const DeviceAig& graph, const DeviceAnalysis& analysis,
                    const DeviceCutSet& cuts, std::uint32_t max_depth,
                    bool allow_zero_gain = false, cudaStream_t stream = nullptr);
  Status run_refactor_device(const DeviceAig& graph, const DeviceAnalysis& timing,
                             std::uint32_t max_depth, unsigned max_leaves, bool zero_gain,
                             cudaStream_t stream = nullptr);
  SelectedView selected_view() const { return selected_view_; }

  std::size_t bytes() const {
    return library_.bytes() + hash_.bytes() + matches_.bytes() + results_.bytes() +
           claims_.bytes() + selected_.bytes();
  }

 private:
  Status run_impl(const DeviceAig& graph, const DeviceAnalysis& analysis,
                  const DeviceCutSet& cuts, std::uint32_t max_depth, std::vector<Candidate>* out,
                  SelectionStats* selection, bool allow_zero_gain, cudaStream_t stream);

  detail::WordBuffer library_, hash_, matches_, results_, claims_, selected_;
  std::uint32_t library_graphs_ = 0;
  SelectedView selected_view_;
};

}  // namespace aig::gpu
