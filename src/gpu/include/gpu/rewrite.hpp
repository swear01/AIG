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
  // Each range is checked for order into `found` and linked as it arrives.
  Status link(const Aig& source, AigView graph, Lit* device, Lit* parents, std::uint32_t* found);
  Status finish();

 private:
  cudaStream_t stream_ = nullptr;
  std::array<cudaEvent_t, 2> transferred_{};
  Lit* staging_ = nullptr;
};

// What one ranked commit attempt read and produced. Tests attach a list of
// these to compare each device step with a host reference. Nothing else
// reads the graph back.
struct CommitTrace {
  unsigned retry = 0;
  bool finished = false;  // false: the attempt was abandoned, see parallel_commit
  std::uint32_t bound = 0, depth = 0;
  NodeId first_and = 0;
  std::vector<Lit> fanin0, fanin1, pos;        // graph before the batch
  std::vector<std::uint32_t> level, rev_level;  // its analysis
  std::vector<Lit> winners;                    // selected replacement records
  std::vector<std::uint32_t> rejected;         // budget or prune decisions, by root
  std::vector<Lit> raw0, raw1;                 // batch before any winner is dropped
  std::uint32_t uphill = 0;                    // replacements naming a node at or above their root
  std::vector<std::uint32_t> dropped;          // kLitInvalid for roots dropped to break a cycle
  std::vector<Lit> trial0, trial1, trial_pos;  // compact graph before numbering
  std::vector<std::uint32_t> trial_level;
  std::vector<std::uint32_t> pruned;           // mask built after exceeding the bound
  std::vector<NodeId> map;                     // old node -> compact node used for that mask
  std::vector<Lit> final0, final1, final_pos;  // published graph
};

// Carried between the commit attempts of one batch on a ranked graph.
struct RankedCommit {
  bool enabled = false;     // the analysis of the current graph was ranked
  bool has_pruned = false;  // pruned holds a mask for the current graph
  WordBuffer pruned;
  // Exact levels and guessed reverse levels of the snapshot seed_revision,
  // written while its IDs were assigned.
  WordBuffer seed;
  std::uint64_t seed_revision = 0;
  std::vector<CommitTrace>* trace = nullptr;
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
  // Device memory held between calls: the snapshots and every retained buffer.
  std::size_t device_bytes() const;
  // Tests record every ranked commit attempt here. Pass null to stop.
  void trace_ranked_commits(std::vector<detail::CommitTrace>* out) { ranked_commit_.trace = out; }

  Result<Aig> round(const Aig& graph, std::uint32_t max_depth, RoundStats* stats = nullptr,
                    bool allow_zero_gain = false);

 private:
  Result<Snapshot> rewrite_impl(const Aig* input, std::uint32_t max_depth,
                                std::uint32_t rounds, bool allow_zero_gain,
                                std::vector<RoundStats>* profile,
                                std::optional<unsigned> refactor_leaves = std::nullopt,
                                const ResubSearchOptions* resub_options = nullptr);

  Result<Snapshot> balance_impl(const Aig* input, std::uint32_t max_depth, bool prefer_sharing);

  // A host graph is checked and measured on the device after its upload. upload_input
  // leaves the depth unknown; the caller measures it and passes it to admit_input, which
  // applies the bound. A graph rejected by either is dropped from its slot.
  Result<void> upload_input(const Aig& input, int slot);
  Result<void> admit_input(int slot, std::uint32_t depth, std::uint32_t max_depth);
  Result<void> admit_analyzed_input(int slot, std::uint32_t max_depth);
  void drop_input(int slot);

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
  detail::WordBuffer scan_scratch_;
  detail::BalanceUpload balance_upload_;
  detail::RankedCommit ranked_commit_;
};

}  // namespace aig::gpu
