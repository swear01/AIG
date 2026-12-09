#pragma once
// Thin boundary between the command loop and the optimization engine.
// The command loop only parses commands and prints markers; everything that
// touches the AIG lives behind this interface.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "aig/aig.hpp"
#include "analysis/cpu_executor.hpp"
#include "refactor/options.hpp"

namespace aig::cli {

template <class T = void>
using Result = std::expected<T, std::string>;

struct RewriteOptions {
  std::optional<std::uint32_t> max_depth;  // unset: max(depth at last read, current depth)
  std::uint32_t rounds = 1;  // rounds in one command; 0 = until a round removes no AND
  bool zero_gain = false;    // -z: also accept replacements that remove no AND (gain 0)
};

struct BalanceOptions {
  std::optional<std::uint32_t> max_depth;
  bool prefer_sharing = false;
};

struct RefactorOptions {
  std::optional<std::uint32_t> max_depth;
  unsigned max_leaves = kRefactorDefaultLeaves;
  bool zero_gain = false;
  bool allow_deeper = false;
};

struct RewritePairOptions {
  std::optional<std::uint32_t> max_depth;
  std::optional<std::uint64_t> max_candidates;
};

struct ResubOptions {
  std::optional<std::uint32_t> max_depth;
  std::uint32_t max_leaves = 8;
  std::uint32_t max_new_nodes = 1;
  bool zero_gain = false;
  bool preserve_levels = false;
  std::uint32_t odc_levels = 0;  // -F: fanout levels of observability don't-cares
};

struct FraigOptions {
  std::optional<std::uint32_t> max_depth;
  std::uint32_t max_leaves = 16;   // -K: leaf limit of a proof window
  std::uint32_t max_window = 256;  // -N: ANDs a window may expand
  std::uint32_t words = 64;        // -W: random simulation words per round
  std::uint32_t rounds = 1;        // 0 = until a round neither merges nor refutes anything new
  std::uint32_t conflicts = 1000;  // -C: conflict limit of one SAT call; 0 = no SAT stage
};

struct SopBalanceOptions {
  std::optional<std::uint32_t> max_depth;
  std::uint32_t relax = 0;   // levels allowed above the best depth the covers reach
  std::uint32_t rounds = 1;  // 0 = until a round no longer lowers the depth
};

struct Stats {
  std::uint64_t ands = 0;
  std::uint64_t depth = 0;
  std::uint64_t pis = 0;
  std::uint64_t pos = 0;
};

class Engine {
 public:
  virtual ~Engine() = default;

  virtual Result<> read(const std::filesystem::path& input) = 0;
  virtual Result<> rewrite(const RewriteOptions& options) = 0;
  virtual Result<> balance(const BalanceOptions& options) = 0;
  virtual Result<> refactor(const RefactorOptions&) {
    return std::unexpected(std::string("refactor is not available"));
  }
  virtual Result<> rewrite_pair(const RewritePairOptions& options) = 0;
  virtual Result<> resub(const ResubOptions&) {
    return std::unexpected("resub is not available");
  }
  // `report` receives the lines of `-v`.
  virtual Result<> fraig(const FraigOptions&, std::string* = nullptr) {
    return std::unexpected("fraig is not available");
  }
  virtual Result<> sop_balance(const SopBalanceOptions&, std::string* = nullptr) {
    return std::unexpected("rewrite -d is not available");
  }
  virtual Result<> run() = 0;
  virtual Result<Stats> stats() = 0;
  virtual Result<> write(const std::filesystem::path& output) = 0;
  // Called at end of script / EOF: execute work that is still pending.
  virtual Result<> finish() = 0;
};

// Engine over a real AIG. The rewrite pass is injected so the CLI does not
// depend on the rewrite pipeline; without one, `rewrite` reports an error.
// Phase 1 has no work queue: every rewrite runs immediately, `run` and
// `finish` have nothing to do.
class GraphEngine final : public Engine {
 public:
  // One rewrite round over a snapshot with the resolved depth bound D. The
  // result must be a topological Aig; the engine checks it before adopting it.
  using RewriteFn = std::function<Result<Aig>(const Aig&, std::uint32_t max_depth, bool zero_gain)>;
  using ResubFn = std::function<Result<Aig>(const Aig&, std::uint32_t max_depth,
                                           const ResubOptions& options)>;

  using RefactorFn = std::function<Result<Aig>(const Aig&, std::uint32_t max_depth,
                                              unsigned max_leaves, bool zero_gain)>;

  struct RewriteSummary {
    std::uint32_t ands;
    std::uint32_t depth;
  };

  struct ResidentBackend {
    // A null input continues the last committed snapshot.
    std::function<Result<RewriteSummary>(const Aig*, std::uint32_t max_depth,
                                         std::uint32_t rounds, bool zero_gain)> rewrite;
    std::function<Result<RewriteSummary>(const Aig*, std::uint32_t max_depth,
                                         unsigned max_leaves, bool zero_gain)> refactor{};
    std::function<Result<Aig>()> download;
    std::function<void()> reset;
    std::function<Result<RewriteSummary>(const Aig*, std::uint32_t max_depth,
                                        bool prefer_sharing)> balance{};
    std::function<Result<RewriteSummary>(const Aig*, std::uint32_t max_depth,
                                         const ResubOptions&)> resub{};
    std::function<Result<RewriteSummary>(const Aig*, std::uint32_t max_depth,
                                         const FraigOptions&, std::string* report)> fraig{};
    std::function<Result<RewriteSummary>(const Aig*, std::uint32_t max_depth,
                                         const SopBalanceOptions&, std::string* report)>
        sop_balance{};
  };

  void set_threads(std::uint32_t threads) { threads_ = threads; }
  void set_resub(ResubFn resub) { resub_fn_ = std::move(resub); }

  GraphEngine() = default;
  explicit GraphEngine(RewriteFn rewrite_fn, RefactorFn refactor_fn = {})
      : rewrite_fn_(std::move(rewrite_fn)), refactor_fn_(std::move(refactor_fn)) {}
  explicit GraphEngine(ResidentBackend resident, RefactorFn refactor_fn = {})
      : refactor_fn_(std::move(refactor_fn)), resident_(std::move(resident)) {}

  Result<> read(const std::filesystem::path& input) override;
  Result<> rewrite(const RewriteOptions& options) override;
  Result<> balance(const BalanceOptions& options) override;
  Result<> refactor(const RefactorOptions& options) override;
  Result<> rewrite_pair(const RewritePairOptions& options) override;
  Result<> resub(const ResubOptions& options) override;
  Result<> fraig(const FraigOptions& options, std::string* report) override;
  Result<> sop_balance(const SopBalanceOptions& options, std::string* report) override;
  Result<> run() override;
  Result<Stats> stats() override;
  Result<> write(const std::filesystem::path& output) override;
  Result<> finish() override;

 private:
  void publish_resident(RewriteSummary summary);
  bool has_graph() const { return graph_ || resident_stats_; }
  Result<std::uint32_t> depth_bound(std::optional<std::uint32_t> requested) const;

  RewriteFn rewrite_fn_;
  RefactorFn refactor_fn_;
  ResubFn resub_fn_;
  ResidentBackend resident_;
  // Exactly one is set when a host or resident snapshot is authoritative.
  std::optional<Aig> graph_;
  std::optional<Stats> resident_stats_;
  std::uint32_t threads_ = 0;
  std::unique_ptr<CpuExecutor> balance_executor_;
  std::optional<std::uint32_t> host_depth_;
  std::uint32_t read_depth_ = 0;  // depth right after the last read
};

}  // namespace aig::cli
