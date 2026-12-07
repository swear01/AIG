#pragma once

#include "eval/candidate.hpp"
#include "gpu/analysis.hpp"
#include "resub/search.hpp"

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

// Owns the uploaded NPN library and shared candidate and selection scratch.
// Calls use a single device and the stream that produced their inputs.
class CandidateEvaluator {
 public:
  // Replaces out on success with at most one candidate per AND.
  Status run(const DeviceAig& graph, const DeviceAnalysis& analysis, DeviceCutSet& cuts,
             std::uint32_t max_depth, std::vector<Candidate>& out, bool allow_zero_gain = false,
             cudaStream_t stream = nullptr);

  // Selects compatible winners on the device and returns only their replacements.
  Status run_selected(const DeviceAig& graph, const DeviceAnalysis& analysis,
                      DeviceCutSet& cuts, std::uint32_t max_depth,
                      std::vector<Candidate>& out, SelectionStats& stats,
                      bool allow_zero_gain = false, cudaStream_t stream = nullptr);

  // Enqueues evaluation and selection without reading intermediate results.
  // The view borrows evaluator storage until the next run or destruction.
  // A device mask of one byte per node limits evaluation to marked roots.
  Status run_device(const DeviceAig& graph, const DeviceAnalysis& analysis,
                    DeviceCutSet& cuts, std::uint32_t max_depth,
                    bool allow_zero_gain = false, cudaStream_t stream = nullptr,
                    const std::uint8_t* active = nullptr);
  Status run_refactor_device(const DeviceAig& graph, const DeviceAnalysis& timing,
                             std::uint32_t max_depth, unsigned max_leaves, bool zero_gain,
                             cudaStream_t stream = nullptr, const std::uint8_t* active = nullptr);
  Status run_resub_device(const DeviceAig& graph, const DeviceAnalysis& analysis,
                          std::uint32_t max_depth, const ResubSearchOptions& options,
                          cudaStream_t stream = nullptr);
  SelectedView selected_view() const { return selected_view_; }

  // Debug knobs are fixed for the process. The rewrite loop does not read the environment.
  void set_cut_debug(bool recycle, bool pool_stats, bool match_hash) {
    recycle_cuts_ = recycle;
    pool_stats_ = pool_stats;
    match_hash_ = match_hash;
  }

  // Commit has finished reading this pass. Drop the candidate, claim, and winner
  // buffers so the next operator does not keep their high-water allocation.
  // Each release waits for the whole device, so no stream is needed.
  Status release_pass() {
    selected_view_ = {};
    if (auto status = results_.discard(); !status) return status;
    if (auto status = claims_.discard(); !status) return status;
    return selected_.discard();
  }

  std::size_t bytes() const {
    return library_.bytes() + hash_.bytes() + matches_.bytes() + results_.bytes() +
           claims_.bytes() + selected_.bytes() + resub_fanouts_.bytes() + resub_scan_.bytes();
  }

 private:
  friend class RewriteEngine;

  Status run_alap_device(const DeviceAig& graph, const DeviceAnalysis& analysis,
                         DeviceCutSet& cuts, std::uint32_t max_depth, bool allow_zero_gain);

  Status run_impl(const DeviceAig& graph, const DeviceAnalysis& analysis,
                  DeviceCutSet& cuts, std::uint32_t max_depth, std::vector<Candidate>* out,
                  SelectionStats* selection, bool allow_zero_gain, cudaStream_t stream,
                  const std::uint8_t* active = nullptr, bool alap = false);

  detail::WordBuffer library_, hash_, matches_, results_, claims_, selected_;
  detail::WordBuffer resub_fanouts_, resub_scan_;
  bool recycle_cuts_ = true;
  bool pool_stats_ = false;
  bool match_hash_ = false;
  std::uint32_t library_graphs_ = 0;
  std::uint64_t hash_revision_ = 0;
  SelectedView selected_view_;
  // The last large refactor pass, by zero_gain. It only sizes the first guess, so it is
  // valid for a similar graph (within 2x of its ANDs) and the same cut size.
  struct RefactorDensity {
    std::uint64_t per_2_20 = 0;  // candidates per 2^20 ANDs
    std::uint32_t ands = 0;
    unsigned leaves = 0;
  } refactor_density_[2];
};

}  // namespace aig::gpu
