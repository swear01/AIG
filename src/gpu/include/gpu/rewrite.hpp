#pragma once

#include <array>
#include <optional>

#include "analysis/cpu_executor.hpp"
#include "gpu/evaluate.hpp"
#include "refactor/refactor.hpp"
#include "resub/resub.hpp"
#include "rewrite/rewrite.hpp"

namespace aig::gpu {

struct RoundStats {
  SelectStats select;
  CommitStats commit;
  std::uint32_t candidates = 0;
  // For interleaved ALAP passes, eval_ns includes cut enumeration.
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
  explicit RewriteEngine(std::uint32_t threads = 1,
                         std::optional<std::uint32_t> min_gpu_ands = std::nullopt)
      : cpu_(threads),
        refactor_cpu_(threads),
        cpu_resub_(threads),
        min_gpu_ands_(min_gpu_ands) {}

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
  void reset() { published_ = -1; host_.reset(); }

  Result<Aig> round(const Aig& graph, std::uint32_t max_depth, RoundStats* stats = nullptr,
                    bool allow_zero_gain = false);

  // Set once. rewrite() does not consult the environment on each round.
  struct CutControls {
    // Mutually exclusive. The CLI rejects setting both. force_alap applies only
    // to graphs that already use layered enumeration.
    bool force_alap = false;
    bool force_asap = false;
    bool recycle = true;
    bool pool_stats = false;
    bool match_hash = false;
  };
  void set_cut_controls(CutControls controls) {
    cut_controls_ = controls;
    evaluator_.set_cut_debug(controls.recycle, controls.pool_stats, controls.match_hash);
  }

 private:
  Result<Snapshot> rewrite_impl(const Aig* input, std::uint32_t max_depth,
                                std::uint32_t rounds, bool allow_zero_gain,
                                std::vector<RoundStats>* profile,
                                std::optional<unsigned> refactor_leaves = std::nullopt,
                                const ResubSearchOptions* resub_options = nullptr,
                                bool force_cpu = false);

  Result<Snapshot> balance_impl(const Aig* input, std::uint32_t max_depth, bool prefer_sharing,
                                bool force_cpu);

  Status analyze_current(const DeviceAig& graph);
  Result<const Aig*> download_current();
  bool recover_device_memory(const Error& error);

  template <class Run>
  Result<Snapshot> with_memory_fallback(Run run) {
    auto result = run(false);
    if (result || !recover_device_memory(result.error())) return result;
    auto retry = run(false);
    if (retry || !recover_device_memory(retry.error())) return retry;
    return run(true);
  }

  bool medium_cpu(Snapshot shape) const {
    return !min_gpu_ands_ && shape.ands >= 20480 && shape.ands < 32768 &&
           shape.depth >= 128 && shape.depth < 320;
  }

  std::array<DeviceAig, 3> graphs_;
  int published_ = -1;
  std::optional<Aig> host_;
  std::uint32_t host_depth_ = 0;
  DeviceAnalysis analysis_;
  DeviceCutSet cuts_;
  std::uint64_t cut_revision_ = 0;
  CutSeedPeriod cut_seeds_ = CutSeedPeriod::none;
  bool cut_layered_ = false;
  CandidateEvaluator evaluator_;
  AffectedRoots affected_;
  detail::WordBuffer frontier_device_;
  std::vector<std::uint8_t> cut_required_;
  detail::WordBuffer commit_scratch_, scan_scratch_;
  detail::BalanceUpload balance_upload_;
  CpuExecutor balance_cpu_{1};
  detail::HostCommit host_commit_;
  aig::RewriteEngine cpu_;
  aig::RefactorEngine refactor_cpu_;
  aig::ResubEngine cpu_resub_;
  static constexpr std::uint32_t kMinGpuAnds = 1024;
  std::optional<std::uint32_t> min_gpu_ands_;
  CutControls cut_controls_;
  std::uint64_t alap_rejected_revision_ = 0;
};

}  // namespace aig::gpu
