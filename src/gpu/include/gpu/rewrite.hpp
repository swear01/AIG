#pragma once

#include <array>
#include <memory>
#include <optional>

#include "gpu/evaluate.hpp"
#include "resub/resub.hpp"
#include "rewrite/commit.hpp"
#include "rewrite/select.hpp"

namespace aig::gpu {

struct RoundStats {
  SelectStats select;
  CommitStats commit;
  std::uint32_t candidates = 0;
  std::uint64_t upload_ns = 0, analyze_ns = 0, cuts_ns = 0, eval_ns = 0;
  std::uint64_t select_ns = 0, total_ns = 0;
  std::size_t device_bytes = 0;  // buffers retained after a device round
};


namespace detail {

class BalanceUpload {
 public:
  BalanceUpload() = default;
  ~BalanceUpload();
  BalanceUpload(const BalanceUpload&) = delete;
  BalanceUpload& operator=(const BalanceUpload&) = delete;
  Status prepare();
  bool ready() const { return staging_ != nullptr; }
  Status link(const Aig& source, AigView graph, Lit* device, Lit* parents);
  Status finish();

 private:
  cudaStream_t stream_ = nullptr;
  std::array<cudaEvent_t, 2> transferred_{};
  Lit* staging_ = nullptr;
};

struct HostCommit {
  Aig ordered;
  bool has_ordered = false;
  std::vector<Lit> old_to_new;  // final compact, ordered literals for the input graph
  std::vector<Lit> first, second, pos;
  std::vector<NodeId> order, stack;
  std::vector<std::uint32_t> level, required, rejected;
  std::vector<Lit> winner_words;
  std::vector<NodeId> map, topological, dropped;
  std::vector<std::uint32_t> reverse, pruned;
  const Aig* graph = nullptr;
  const Analysis* timing = nullptr;
};

}  // namespace detail

struct Snapshot {
  std::uint32_t ands;
  std::uint32_t depth;
};

class RewriteEngine {
 public:
  // Passing a canonical input starts a new graph. A null input continues the
  // last published snapshot. An error leaves that snapshot intact.
  Result<Snapshot> rewrite(const Aig* input, std::uint32_t max_depth, std::uint32_t rounds,
                           bool allow_zero_gain, std::vector<RoundStats>* profile = nullptr);
  // Uses the same canonical input and transactional snapshot contract.
  Result<Snapshot> balance(const Aig* input, std::uint32_t max_depth, bool prefer_sharing);
  Result<Snapshot> refactor(const Aig* input, std::uint32_t max_depth, unsigned max_leaves,
                            bool allow_zero_gain);
  Result<Snapshot> resub(const Aig* input, std::uint32_t max_depth,
                         const ResubSearchOptions& options, RoundStats* stats = nullptr);
  Result<Aig> download() const;
  void reset() { published_ = -1; }

  Result<Aig> round(const Aig& graph, std::uint32_t max_depth, RoundStats* stats = nullptr,
                    bool allow_zero_gain = false);

 private:
  Result<Snapshot> rewrite_impl(const Aig* input, std::uint32_t max_depth,
                                std::uint32_t rounds, bool allow_zero_gain,
                                std::vector<RoundStats>* profile,
                                std::optional<unsigned> refactor_leaves = std::nullopt,
                                const ResubSearchOptions* resub_options = nullptr);

  Result<Snapshot> balance_impl(const Aig* input, std::uint32_t max_depth, bool prefer_sharing);

  Status analyze_current(const DeviceAig& graph);
  bool recover_device_memory(const Error& error);

  template <class Run>
  Result<Snapshot> with_memory_retry(Run run) {
    auto result = run();
    if (result || !recover_device_memory(result.error())) return result;
    auto retry = run();
    if (!retry && recover_device_memory(retry.error()))
      retry.error().message += " after releasing GPU scratch and retrying";
    return retry;
  }

  std::array<DeviceAig, 3> graphs_;
  int published_ = -1;
  DeviceAnalysis analysis_;
  DeviceCutSet cuts_;
  struct AlapDeleter { void operator()(detail::AlapCuts*) const; };
  std::unique_ptr<detail::AlapCuts, AlapDeleter> alap_;
  std::uint64_t cut_revision_ = 0;
  bool cut_zero_gain_ = false;
  CandidateEvaluator evaluator_;
  detail::WordBuffer frontier_device_;
  detail::WordBuffer commit_scratch_, scan_scratch_;
  detail::BalanceUpload balance_upload_;
  detail::HostCommit host_commit_;
};

}  // namespace aig::gpu
