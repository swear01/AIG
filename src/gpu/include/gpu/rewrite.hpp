#pragma once

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gpu/evaluate.hpp"
#include "resub/search.hpp"

namespace aig::gpu {

struct SelectStats {
  std::uint32_t rounds = 0;    // selection waves executed
  std::uint32_t selected = 0;

  SelectStats& operator+=(const SelectStats& other) {
    rounds += other.rounds;
    selected += other.selected;
    return *this;
  }
};

struct CommitStats {
  std::uint32_t committed = 0;       // winners in the final graph
  bool depth_fallback = false;       // the final non-deepening retry was used
  std::int64_t gain_sum = 0;         // sum of gains of the committed winners
  std::uint32_t dropped = 0;         // winners dropped by the canonicalizer (dependency cycle); not in committed/gain_sum
  std::uint64_t canon_ns = 0;
  std::uint64_t total_ns = 0;
  std::uint32_t depth_retries = 0;   // additional commits for the depth bound
  std::uint32_t depth_dropped = 0;   // winners excluded by depth repair
  std::uint32_t depth_fallback_dropped = 0;  // depth_dropped when the final fallback was used

  CommitStats& operator+=(const CommitStats& other) {
    committed += other.committed;
    depth_fallback |= other.depth_fallback;
    gain_sum += other.gain_sum;
    dropped += other.dropped;
    canon_ns += other.canon_ns;
    total_ns += other.total_ns;
    depth_retries += other.depth_retries;
    depth_dropped += other.depth_dropped;
    depth_fallback_dropped += other.depth_fallback_dropped;
    return *this;
  }
};

struct RoundStats {
  SelectStats select;
  CommitStats commit;
  std::uint32_t candidates = 0;
  std::uint64_t upload_ns = 0, analyze_ns = 0, cuts_ns = 0, eval_ns = 0;
  std::uint64_t select_ns = 0, total_ns = 0;
  std::size_t device_bytes = 0;  // buffers retained after a device round
  // Follow-up rounds after the batch, and what they replaced and removed.
  std::uint32_t followup_rounds = 0, followup_committed = 0, followup_removed = 0;
  // Times the rounds ran out of node slots and continued on a renumbered graph.
  std::uint32_t followup_restarts = 0;
};


// Bounds of `fraig`. K is the leaf limit of a proof window, N the ANDs a window may expand
// while it looks for a frontier within K, W the random simulation words of a round.
inline constexpr unsigned kFraigMinLeaves = 2, kFraigMaxLeaves = 16, kFraigDefaultLeaves = 16;
inline constexpr unsigned kFraigMinWindow = 1, kFraigMaxWindow = 1024, kFraigDefaultWindow = 256;
inline constexpr unsigned kFraigMaxWords = 4096, kFraigDefaultWords = 64;
// Conflict limit of one call of the SAT stage; 0 turns the stage off.
inline constexpr unsigned kFraigMaxConflicts = 1u << 30, kFraigDefaultConflicts = 100000;

struct FraigOptions {
  unsigned max_leaves = kFraigDefaultLeaves;
  unsigned max_window = kFraigDefaultWindow;
  unsigned words = kFraigDefaultWords;
  std::uint32_t rounds = 0;  // 0 = until a round merges nothing
  // The SAT stage: conflicts per call (0 = no SAT stage) and CPU threads (0 = all).
  unsigned conflicts = kFraigDefaultConflicts;
  unsigned threads = 0;
};

// One round of `fraig`. The times are filled only when a profile is requested.
struct FraigStats {
  std::uint32_t ands_before = 0, ands_after = 0;
  std::uint32_t candidates = 0;  // ANDs that simulation could not tell from a lower node
  // refuted: before or by the window proof; pre_refuted: the part refuted before it, by a
  // sweep of new random patterns or by one justification attempt.
  std::uint32_t proved = 0, refuted = 0, unknown = 0;
  std::uint32_t patterns = 0;    // counterexamples stored for the next round
  std::uint32_t merged = 0;      // proved candidates the commit applied
  // After the window proof: open candidates that a counterexample of this round separates
  // from their representative in simulation, and the SAT stage. sat_open: conflict limit
  // reached. sat_patterns: SAT counterexamples stored for the next round. sat_heads: class
  // heads whose call ran ahead of their members, open ones included.
  std::uint32_t justified = 0, split = 0, sat_calls = 0, sat_proved = 0, sat_refuted = 0, sat_open = 0;
  std::uint32_t sat_waves = 0, sat_patterns = 0, sat_cancelled = 0, sat_heads = 0, pre_refuted = 0;
  // sat_escalated: calls past the first conflict level. sat_known_open: pairs the round
  // before left open, run at the first level only.
  std::uint32_t sat_escalated = 0, sat_known_open = 0;
  std::uint64_t simulate_ns = 0, classes_ns = 0, pre_ns = 0, prove_ns = 0, commit_ns = 0, total_ns = 0;
  // sat_ns: the solver calls. refine_ns: transfers and counterexample simulation around them.
  std::uint64_t sat_ns = 0, refine_ns = 0;
};

// Options of `sopbalance`. The target depth is the best depth the balanced covers reach plus
// `relax`, never above the input depth.
struct SopBalanceOptions {
  std::uint32_t relax = 0;
  std::uint32_t rounds = 1;  // 0 = until a round no longer lowers the depth
  bool area = false;         // `cover`: as few 4-input cuts as possible, one round
  std::uint32_t leaves = 4;  // leaves of a cut: 4 (table driven) to 6 (sopbalance6.cu)
  std::uint32_t cuts = 8;    // with leaves > 4: cuts a node keeps, its own AND included (2 to 16)
};

// One round of `sopbalance`. The times are filled only when a profile is requested.
struct SopBalanceStats {
  std::uint32_t ands_before = 0, ands_after = 0;
  std::uint32_t depth_before = 0, best_depth = 0, target = 0, depth_after = 0;
  // ANDs of the two covers before structural hashing; the cheaper one is committed.
  // cover: 0 = none (the target is the input depth), 1 = keep-or-restructure from the
  // outputs, 2 = area recovery under the required times of the fastest cover, 3 = the cut
  // cover of `cover` (cost_required then counts its cuts).
  std::uint64_t cost_required = 0, cost_recovered = 0;
  std::uint32_t cover = 0;
  std::uint32_t rebuilt = 0;  // nodes replaced by a balanced sum of products
  std::uint64_t select_ns = 0, commit_ns = 0, total_ns = 0;
};

namespace detail {

class Followup;
struct Fraig;
struct SopBalance;

// Test entry of sopbalance: for every 4-input function and `samples` arrival vectors, the
// number whose built tree differs from the predicted arrival, ANDs or function.
Result<std::uint64_t> check_sop_trees(std::uint32_t samples, std::uint32_t seed);

// The same for functions of up to six variables (`rewrite -d -K 5|6`).
Result<std::uint64_t> check_sop_trees6(std::uint32_t samples, std::uint32_t seed);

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

// One named checkpoint as `checkpoints` lists it. `bytes` is the device memory of the
// version's own record: 0 for the live graph, else its delta or its full copy.
struct CheckpointInfo {
  std::string name;
  std::uint32_t ands = 0, depth = 0;
  std::size_t bytes = 0;
  enum class Storage { live, delta, full } storage = Storage::live;
};

namespace detail {
struct Versions;
}

class RewriteEngine {
 public:
  // Passing a canonical input starts a new graph. A null input continues the
  // last published snapshot. An error leaves that snapshot intact.
  Result<Snapshot> rewrite(const Aig* input, std::uint32_t max_depth, std::uint32_t rounds,
                           bool allow_zero_gain, std::vector<RoundStats>* profile = nullptr);
  // Uses the same canonical input and transactional snapshot contract.
  Result<Snapshot> balance(const Aig* input, std::uint32_t max_depth, bool prefer_sharing);
  // dc_support above 0 factors each cut over its satisfiability don't-cares, proven by a
  // support window of that many leaves (see `dcrefactor` in docs/architecture.md).
  Result<Snapshot> refactor(const Aig* input, std::uint32_t max_depth, unsigned max_leaves,
                            bool allow_zero_gain, unsigned dc_support = 0);
  Result<Snapshot> resub(const Aig* input, std::uint32_t max_depth,
                         const ResubSearchOptions& options, RoundStats* stats = nullptr);
  // Merges functionally equivalent nodes, each merge proven. See docs/architecture.md.
  Result<Snapshot> fraig(const Aig* input, std::uint32_t max_depth, const FraigOptions& options,
                         std::vector<FraigStats>* profile = nullptr);
  // Depth-oriented restructuring by balanced sums of products over 4-input cuts. See
  // docs/architecture.md.
  Result<Snapshot> sop_balance(const Aig* input, std::uint32_t max_depth,
                               const SopBalanceOptions& options,
                               std::vector<SopBalanceStats>* profile = nullptr);
  Result<Aig> download() const;
  // Forgets the published graph and every checkpoint.
  void reset();
  // Before a graph of `nodes` nodes replaces one without checkpoints: frees the pass
  // workspaces and graph slots when they were sized for a larger graph. A graph of the same
  // size or larger reuses them.
  void fit_workspaces(std::uint32_t nodes);
  // Publishes a canonical host graph without running a pass.
  Result<Snapshot> adopt(const Aig& input);
  // Normalizes a topological graph as read from a file (aig/aiger.hpp, parse_aiger) on the
  // device and publishes it, forgetting the graph before and every checkpoint. An error
  // leaves both as they were.
  Result<Snapshot> load(const Aig& raw);

  // Checkpoints of published graphs, see docs/architecture.md. `checkpoint` names the
  // published graph (moving the name if it exists); `restore` publishes a named graph,
  // bit-identical to the one named; `discard` forgets a name.
  Result<void> checkpoint(const std::string& name);
  Result<Snapshot> restore(const std::string& name);
  Result<void> discard(const std::string& name);
  std::vector<CheckpointInfo> checkpoints() const;
  struct Shape {
    std::uint32_t nodes, pos;
  };
  std::optional<Shape> published_shape() const {
    if (published_ < 0) return std::nullopt;
    const auto view = graphs_[published_].view();
    return Shape{view.node_count, view.po_count};
  }
  // Returns device memory freed by earlier passes to the driver. The engine keeps it for the
  // next pass otherwise; the graph, the checkpoints and the retained buffers stay.
  void release_unused_memory();
  // Device memory of every stored version, named or not.
  std::size_t checkpoint_bytes() const;
  // Device memory held between calls: the snapshots and every retained buffer.
  std::size_t device_bytes() const;
  // Tests record every ranked commit attempt here. Pass null to stop.
  void trace_ranked_commits(std::vector<detail::CommitTrace>* out) { ranked_commit_.trace = out; }
  // Tests shrink the spare node slots of the follow-up rounds to reach the renumbering.
  void limit_followup_slots(std::uint32_t spare) { followup_spare_ = spare; }
  // Tests make the hop of a restore after `hops` successful ones fail, once.
  void fail_restore_hop(int hops) { restore_fault_ = hops; }
  // The shape of the published graph, whatever happened to the checkpoints.
  std::optional<Snapshot> published_snapshot() const {
    if (published_ < 0) return std::nullopt;
    const auto view = graphs_[published_].view();
    return Snapshot{view.node_count - view.first_and, graphs_[published_].depth()};
  }

  Result<Aig> round(const Aig& graph, std::uint32_t max_depth, RoundStats* stats = nullptr,
                    bool allow_zero_gain = false);

 private:
  Result<Snapshot> rewrite_impl(const Aig* input, std::uint32_t max_depth,
                                std::uint32_t rounds, bool allow_zero_gain,
                                std::vector<RoundStats>* profile,
                                std::optional<unsigned> refactor_leaves = std::nullopt,
                                const ResubSearchOptions* resub_options = nullptr);

  Result<Snapshot> balance_impl(const Aig* input, std::uint32_t max_depth, bool prefer_sharing);
  Result<Snapshot> fraig_impl(const Aig* input, std::uint32_t max_depth,
                              const FraigOptions& options, std::vector<FraigStats>* profile);
  // Simulates, lists the candidates and proves them. A round with a proved candidate
  // leaves a selection for the commit in the evaluator.
  Status fraig_round(DeviceAig& graph, const FraigOptions& options, FraigStats& stats,
                     bool timed);
  Result<Snapshot> sop_balance_impl(const Aig* input, std::uint32_t max_depth,
                                    const SopBalanceOptions& options,
                                    std::vector<SopBalanceStats>* profile);
  // Chooses the cover of one round and leaves its replacements for the commit in the
  // evaluator. Leaves no selection when the round cannot lower the depth.
  Status sop_balance_round(DeviceAig& graph, const SopBalanceOptions& options,
                           SopBalanceStats& stats, bool timed);
  Status sop_balance_round_wide(DeviceAig& graph, const SopBalanceOptions& options,
                                SopBalanceStats& stats, bool timed);
  Status area_cover_round(DeviceAig& graph, std::uint32_t bound, SopBalanceStats& stats, bool timed);

  // A host graph is checked and measured on the device after its upload. upload_input
  // leaves the depth unknown; the caller measures it and passes it to admit_input, which
  // applies the bound. A graph rejected by either is dropped from its slot.
  Result<void> upload_input(const Aig& input, int slot);
  Result<void> admit_input(int slot, std::uint32_t depth, std::uint32_t max_depth);
  Result<void> admit_analyzed_input(int slot, std::uint32_t max_depth);
  void drop_input(int slot);

  Status analyze_current(const DeviceAig& graph);
  // Runs follow-up rounds on graphs_[current] until one no longer lowers the AND count.
  // `base_nodes` is the size of the graph the batch started from.
  Status follow_up(int& current, std::uint32_t base_nodes, std::uint32_t max_depth,
                   const unsigned* refactor_leaves, bool release_records, RoundStats& stats,
                   const ResubSearchOptions* resub_options = nullptr);
  bool recover_device_memory(const Error& error, int keep_slot = -1);
  // Frees every pass workspace and the storage of the graph slots other than the published
  // one and `keep_slot`. Waits for the device.
  bool discard_workspaces(int keep_slot);
  // Called after a pass that may have published a new graph. `slot` and `revision` name the
  // graph published before it, still intact in its slot.
  Result<void> track_commit(int slot, std::uint64_t revision);
  template <class Run>
  Result<Snapshot> tracked(Run run) {
    const int slot = published_;
    const auto revision = slot >= 0 ? graphs_[slot].revision_ : 0;
    auto result = run();
    if (!result) return result;
    if (auto tracked = track_commit(slot, revision); !tracked)
      return std::unexpected(tracked.error());
    return result;
  }
  Result<void> reroot_child(int child);
  void encode_children(int version, const AigView& graph, int except = -1);
  void prune(int version);
  Status splice(int version);
  Status materialize(int version, detail::WordBuffer& out, AigView& view);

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
  // Balance candidates per 2^20 ANDs in the last pass; it sizes the next first guess.
  std::uint64_t balance_density_ = 0;
  // The most nodes of a graph uploaded since the workspaces were last freed.
  std::uint32_t sized_nodes_ = 0;
  DeviceAnalysis analysis_;
  DeviceCutSet cuts_;
  struct AlapDeleter { void operator()(detail::AlapCuts*) const; };
  std::unique_ptr<detail::AlapCuts, AlapDeleter> alap_;
  CandidateEvaluator evaluator_;
  // A complete search with no candidates. A new graph always gets a new revision.
  struct EmptyResub {
    std::uint64_t revision = 0;
    std::uint32_t max_depth = 0;
    ResubSearchOptions options;
  } empty_resub_;
  // One word per node from the commit and one byte per root from the evaluation, for
  // the first follow-up round.
  detail::WordBuffer followup_info_, found_device_;
  struct FollowupDeleter { void operator()(detail::Followup*) const; };
  std::unique_ptr<detail::Followup, FollowupDeleter> followup_;
  std::uint32_t followup_spare_ = ~0u;
  int restore_fault_ = -1;
  struct FraigDeleter { void operator()(detail::Fraig*) const; };
  std::unique_ptr<detail::Fraig, FraigDeleter> fraig_;
  struct SopBalanceDeleter { void operator()(detail::SopBalance*) const; };
  std::unique_ptr<detail::SopBalance, SopBalanceDeleter> sop_balance_;
  detail::WordBuffer scan_scratch_;
  detail::BalanceUpload balance_upload_;
  detail::RankedCommit ranked_commit_;
  struct VersionsDeleter { void operator()(detail::Versions*) const; };
  std::unique_ptr<detail::Versions, VersionsDeleter> versions_;
};

}  // namespace aig::gpu
