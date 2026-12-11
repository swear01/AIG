#pragma once

#include "eval/candidate.hpp"
#include "gpu/analysis.hpp"
#include "resub/search.hpp"

namespace aig::gpu {

namespace detail {
struct AlapCuts;
struct HashView;
}

// One follow-up round: the graph as the earlier rounds of the pass left it, and the
// roots to evaluate. Levels are upper bounds and there are no reverse levels.
struct FollowupInput {
  AigView graph;
  AnalysisView analysis;
  const NodeId* roots = nullptr;
  std::uint32_t count = 0;
  std::uint8_t* found = nullptr;  // one byte per node, set where a candidate was found
  std::uint32_t capacity = 0;     // node slots; the rounds append new ANDs to the graph
  // The device copies of `count` and of the stop word of the rounds. An evaluation enqueued
  // ahead of its frontier reads the root count from `listed` and does nothing while `halt`
  // is set.
  const std::uint32_t* listed = nullptr;
  const std::uint32_t* halt = nullptr;
  // Where such an evaluation stops the rounds, and asks the host to evaluate this list.
  std::uint32_t* stop = nullptr;
  std::uint32_t* host_evaluate = nullptr;
};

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
  std::uint32_t waves = 0;  // claim/win waves the selection ran
  // The most ANDs all records add together. The commit sizes its rebuild by it.
  std::uint32_t max_new_ands = ~0u;
  // Set when records keep the ANDs they replace (they duplicate shared logic): the ANDs all
  // records add on top of the old ones. The commit then sizes its rebuild by both.
  std::uint32_t added_ands = ~0u;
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
  // `found` takes one byte per node and is set where a positive-gain candidate was found.
  Status run_refactor_device(const DeviceAig& graph, const DeviceAnalysis& timing,
                             std::uint32_t max_depth, unsigned max_leaves, bool zero_gain,
                             cudaStream_t stream = nullptr, const std::uint8_t* active = nullptr,
                             std::uint8_t* found = nullptr);
  Status run_resub_device(const DeviceAig& graph, const DeviceAnalysis& analysis,
                          std::uint32_t max_depth, const ResubSearchOptions& options,
                          cudaStream_t stream = nullptr, std::uint8_t* found = nullptr);
  // Evaluates the listed roots and selects winners. Every candidate has positive gain and
  // a level no higher than its root. `leaves` selects refactor and `resub` resub.
  Status run_followup(const FollowupInput& in, const detail::HashView& hash,
                      std::uint32_t max_depth, const unsigned* leaves, std::uint32_t& candidates,
                      std::uint32_t& winners, const ResubSearchOptions* resub = nullptr);
  SelectedView selected_view() const { return selected_view_; }

  // How many roots and candidates the follow-up buffers of earlier rewrite rounds hold.
  struct FollowupCapacity {
    std::uint32_t roots = 0, candidates = 0;
  };
  FollowupCapacity followup_capacity() const;
  // Reserves the selection buffers of rewrite_followup_device at this capacity.
  Status prepare_followup_device(const FollowupInput& in, FollowupCapacity capacity);
  // Enqueues a rewrite follow-up evaluation and selection that reads nothing back: the root
  // count comes from in.listed, and a round with more roots or candidates than `capacity`
  // stops for the host. The winners stay on the device in selected_view().
  Status rewrite_followup_device(const FollowupInput& in, const detail::HashView& hash,
                                 std::uint32_t max_depth, FollowupCapacity capacity,
                                 std::uint32_t grid, cudaStream_t stream = nullptr);

  // Commit has finished reading this pass. Drop the claim tables so the next operator does
  // not keep their high-water allocation; with_records also drops the candidate and winner
  // buffers and the refactor kernel scratch, which cost more to allocate again.
  // Each release waits for the whole device, so no stream is needed.
  Status release_pass(bool with_records) {
    selected_view_ = {};
    if (auto status = claims_.discard(); !status) return status;
    if (!with_records) return {};
    if (auto status = kernel_scratch_.discard(); !status) return status;
    if (auto status = results_.discard(); !status) return status;
    return selected_.discard();
  }

  std::size_t bytes() const {
    return library_.bytes() + hash_.bytes() + matches_.bytes() + results_.bytes() +
           claims_.bytes() + selected_.bytes() + resub_fanouts_.bytes() + resub_scan_.bytes() +
           kernel_scratch_.bytes();
  }

 private:
  friend class RewriteEngine;

  Status run_impl(const DeviceAig& graph, const DeviceAnalysis& analysis,
                  DeviceCutSet& cuts, std::uint32_t max_depth, std::vector<Candidate>* out,
                  SelectionStats* selection, bool allow_zero_gain, cudaStream_t stream,
                  const std::uint8_t* active = nullptr, detail::AlapCuts* plan = nullptr,
                  std::uint8_t* found = nullptr);
  Status rewrite_followup(const FollowupInput& in, const detail::HashView& hash,
                          std::uint32_t max_depth, std::uint32_t& candidates);
  Status refactor_followup(const FollowupInput& in, const detail::HashView& hash,
                           std::uint32_t max_depth, unsigned leaves, std::uint32_t& candidates);
  Status resub_followup(const FollowupInput& in, std::uint32_t max_depth,
                        const ResubSearchOptions& options, std::uint32_t& candidates);
  // Resub on every AND, or on the listed roots of a follow-up round (`follow_up`), selecting
  // winners over `select_nodes` node slots.
  Status resub_core(AigView graph, AnalysisView analysis, std::uint32_t max_depth,
                    const ResubSearchOptions& options, const NodeId* roots,
                    std::uint32_t root_count, std::uint8_t* found, std::uint32_t select_nodes,
                    bool follow_up, cudaStream_t stream, std::uint32_t& candidates);

  // Candidate and winner counts, then a root count, ahead of the follow-up matches.
  static constexpr std::size_t kFollowupHeader = 3;
  detail::WordBuffer library_, hash_, matches_, results_, claims_, selected_;
  detail::WordBuffer resub_fanouts_, resub_scan_;
  // Working arrays of the refactor and resub root kernels.
  detail::WordBuffer kernel_scratch_;
  std::uint32_t scratch_threads_ = 0;  // most threads one of them launches; 0 until asked
  // Support leaves of the satisfiability don't-cares of the running refactor; 0 for none.
  unsigned refactor_dc_support_ = 0;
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
