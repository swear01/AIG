#pragma once
// Thin boundary between the command loop and the optimization engine.
// The command loop only parses commands and prints markers; everything that
// touches the AIG lives behind this interface.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <vector>
#include <optional>
#include <string>
#include <utility>

#include "aig/aig.hpp"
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
  // Leaves of the window that proves which cut-leaf assignments occur; 0 factors the exact
  // function (`refactor`), above 0 uses the other rows as don't-cares (`dcrefactor`).
  unsigned dc_support = 0;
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

struct RewireOptions {
  std::optional<std::uint32_t> max_depth;
  std::uint32_t leaves = 11;    // -K: leaf limit of a window
  std::uint32_t window = 96;    // -N: ANDs a window may hold
  std::uint32_t fanins = 8;     // -F: fanin limit of a multi-input AND
  std::uint32_t adds = 4;       // -G: fanins added to one node per move
  std::uint32_t locality = 0;   // -L: only fanins within this many edges (0 = whole window)
  std::uint32_t rounds = 10;    // -I: window rounds
  std::uint32_t moves = 2000;   // -M: move limit per window and round
  std::uint32_t patience = 20;  // -P: stop after P x supernodes rejected moves in a row
  std::uint32_t chains = 1;     // -C: independent chains per window
  std::uint32_t seed = 1;       // -S
  double seconds = 0;           // -T: stop starting rounds after this (0 = no limit)
};

struct FraigOptions {
  std::optional<std::uint32_t> max_depth;
  std::uint32_t max_leaves = 16;   // -K: leaf limit of a proof window
  std::uint32_t max_window = 256;  // -N: ANDs a window may expand
  std::uint32_t words = 64;        // -W: random simulation words per round
  std::uint32_t rounds = 0;        // 0 = until a round merges nothing
  std::uint32_t conflicts = 100000;  // -C: conflict limit of one SAT call; 0 = no SAT stage
};

struct SopBalanceOptions {
  std::optional<std::uint32_t> max_depth;
  std::uint32_t relax = 0;   // levels allowed above the best depth the covers reach
  std::uint32_t rounds = 1;  // 0 = until a round no longer lowers the depth
  bool area = false;         // `restructure --area`: as few 4-input cuts as possible under the depth limit
  std::uint32_t leaves = 4;  // -K: leaves of a cut (4 to 6)
  std::uint32_t cuts = 8;    // -C: cuts a node keeps with -K 5 or 6 (2 to 16)
};

// One named checkpoint. `bytes` is the memory the checkpoint holds by itself: 0 for the
// current graph, else its delta or its full copy.
struct CheckpointLine {
  std::string name;
  std::uint64_t ands = 0, depth = 0, bytes = 0;
  std::string storage;  // live, delta or full
};

// Bytes of a full graph copy: two fanin literals per node and one literal per PO.
constexpr std::uint64_t full_graph_bytes(std::uint64_t nodes, std::uint64_t pos) {
  return sizeof(Lit) * (2 * nodes + pos);
}

struct CheckpointList {
  std::vector<CheckpointLine> lines;
  std::uint64_t total_bytes = 0;  // every stored version, named or not
  std::uint64_t graph_bytes = 0;  // a full copy of the current graph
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
  virtual Result<> rewire(const RewireOptions&, std::string* = nullptr) {
    return std::unexpected("rewire is not available");
  }
  virtual Result<> fraig(const FraigOptions&, std::string* = nullptr) {
    return std::unexpected("fraig is not available");
  }
  virtual Result<> sop_balance(const SopBalanceOptions& options, std::string* = nullptr) {
    return std::unexpected(options.area ? "restructure --area is not available" : "restructure is not available");
  }
  // Named snapshots of the current graph (docs/architecture.md, 檢查點).
  virtual Result<> checkpoint(const std::string&) {
    return std::unexpected(std::string("checkpoint is not available"));
  }
  virtual Result<> restore(const std::string&) {
    return std::unexpected(std::string("restore is not available"));
  }
  virtual Result<> discard(const std::string&) {
    return std::unexpected(std::string("discard is not available"));
  }
  virtual Result<CheckpointList> checkpoints() {
    return std::unexpected(std::string("checkpoints is not available"));
  }
  virtual Result<> run() = 0;
  virtual Result<Stats> stats() = 0;
  virtual Result<> write(const std::filesystem::path& output) = 0;
  // Called at end of script / EOF: execute work that is still pending.
  virtual Result<> finish() = 0;
};

// Engine over a real AIG. Every pass runs on the device through the injected backend. `read`
// decodes the file on the host and hands the graph to the backend's `load`, which normalizes
// and publishes it on the device; from then on the device snapshot is authoritative and only
// `write` downloads it. A backend without `load` (tests) gets the host-normalized graph with
// the first pass instead.
class GraphEngine final : public Engine {
 public:
  struct RewriteSummary {
    std::uint32_t ands;
    std::uint32_t depth;
  };

  struct DeviceBackend {
    // A null input continues the last committed snapshot.
    std::function<Result<RewriteSummary>(const Aig*, std::uint32_t max_depth,
                                         std::uint32_t rounds, bool zero_gain)> rewrite{};
    std::function<Result<RewriteSummary>(const Aig*, std::uint32_t max_depth,
                                         unsigned max_leaves, bool zero_gain,
                                         unsigned dc_support)> refactor{};
    std::function<Result<Aig>()> download{};
    // Forgets the device snapshot and its checkpoints before a graph of `nodes` nodes. Only a
    // backend without `load` uses it; `load` replaces the snapshot itself and fits the pass
    // workspaces to the new graph.
    std::function<void(std::uint32_t nodes)> reset{};
    std::function<Result<RewriteSummary>(const Aig*, std::uint32_t max_depth,
                                        bool prefer_sharing)> balance{};
    std::function<Result<RewriteSummary>(const Aig*, std::uint32_t max_depth,
                                         const ResubOptions&)> resub{};
    // The graph is `nullptr` while it lives on the device; the pass downloads it itself.
    std::function<Result<RewriteSummary>(const Aig*, std::uint32_t max_depth,
                                         const RewireOptions&, std::string* report)> rewire{};
    std::function<Result<RewriteSummary>(const Aig*, std::uint32_t max_depth,
                                         const FraigOptions&, std::string* report)> fraig{};
    std::function<Result<RewriteSummary>(const Aig*, std::uint32_t max_depth,
                                         const SopBalanceOptions&, std::string* report)>
        sop_balance{};
    // Publishes a host graph without a pass, so it can be checkpointed on the device.
    std::function<Result<RewriteSummary>(const Aig&)> adopt{};
    // Normalizes a graph as parsed from a file on the device and publishes it, dropping the
    // snapshot and checkpoints before only on success. Without it, `read` normalizes on the
    // host and keeps the graph there until the first pass.
    std::function<Result<RewriteSummary>(const Aig& raw)> load{};
    std::function<Result<>(const std::string&)> checkpoint{};
    std::function<Result<RewriteSummary>(const std::string&)> restore{};
    std::function<Result<>(const std::string&)> discard{};
    // The shape of the published graph, read after a failed restore.
    std::function<std::optional<RewriteSummary>()> current{};
    std::function<CheckpointList()> checkpoints{};
  };

  GraphEngine() = default;
  explicit GraphEngine(DeviceBackend device) : device_(std::move(device)) {}

  Result<> read(const std::filesystem::path& input) override;
  Result<> load_device(const Aig& raw);
  Result<> rewrite(const RewriteOptions& options) override;
  Result<> balance(const BalanceOptions& options) override;
  Result<> refactor(const RefactorOptions& options) override;
  Result<> rewrite_pair(const RewritePairOptions& options) override;
  Result<> resub(const ResubOptions& options) override;
  Result<> rewire(const RewireOptions& options, std::string* report) override;
  Result<> fraig(const FraigOptions& options, std::string* report) override;
  Result<> sop_balance(const SopBalanceOptions& options, std::string* report) override;
  Result<> checkpoint(const std::string& name) override;
  Result<> restore(const std::string& name) override;
  Result<> discard(const std::string& name) override;
  Result<CheckpointList> checkpoints() override;
  Result<> run() override;
  Result<Stats> stats() override;
  Result<> write(const std::filesystem::path& output) override;
  Result<> finish() override;

 private:
  void publish(RewriteSummary summary);
  bool has_graph() const { return graph_ || device_stats_; }
  std::uint32_t current_depth() const;
  Result<std::uint32_t> depth_bound(std::optional<std::uint32_t> requested) const;
  // Runs one pass on the host graph (uploaded first) or on the device snapshot.
  template <class Pass>
  Result<> run_pass(const Pass& pass);

  DeviceBackend device_;
  // Exactly one is set when a graph is loaded: the host graph just read, or the shape of
  // the device snapshot.
  std::optional<Aig> graph_;
  std::optional<Stats> device_stats_;
  std::uint32_t read_depth_ = 0;  // depth right after the last read
};

}  // namespace aig::cli
