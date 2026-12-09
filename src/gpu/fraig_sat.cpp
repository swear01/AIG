#include "fraig_sat.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "citten.h"

namespace aig::gpu::detail {
namespace {

// Node -> solver literal of one encoding. Open addressing; cleared through the list of used
// slots, so a small cone costs little however large the graph is.
class LiteralMap {
 public:
  LiteralMap() { grow(1024); }

  int find(NodeId node) const {
    for (auto s = slot(node);; s = (s + 1) & mask_) {
      if (keys_[s] == kEmpty) return 0;
      if (keys_[s] == node) return values_[s];
    }
  }
  void insert(NodeId node, int literal) {
    if (2 * (used_.size() + 1) > keys_.size()) grow(2 * keys_.size());
    auto s = slot(node);
    while (keys_[s] != kEmpty) s = (s + 1) & mask_;
    keys_[s] = node;
    values_[s] = literal;
    used_.push_back(static_cast<std::uint32_t>(s));
  }
  void clear() {
    for (const auto s : used_) keys_[s] = kEmpty;
    used_.clear();
  }

 private:
  static constexpr NodeId kEmpty = ~NodeId{0};
  std::size_t slot(NodeId node) const { return (node * 0x9e3779b1u) & mask_; }
  void grow(std::size_t capacity) {
    auto old_keys = std::move(keys_);
    auto old_values = std::move(values_);
    auto old_used = std::move(used_);
    keys_.assign(capacity, kEmpty);
    values_.assign(capacity, 0);
    used_.clear();
    used_.reserve(old_used.size());
    mask_ = capacity - 1;
    for (const auto s : old_used) insert(old_keys[s], old_values[s]);
  }

  std::vector<NodeId> keys_;
  std::vector<int> values_;
  std::vector<std::uint32_t> used_;
  std::size_t mask_ = 0;
};

// The work one call may do: the literals of its clauses, then the solver's ticks, each at
// most this many per conflict of the limit. A conflict on a cone of a few thousand nodes
// costs about a thousand ticks; on a cone of most of a deep graph, one decision costs more.
constexpr std::size_t kTicksPerConflict = 1000;

class PairSolver {
 public:
  explicit PairSolver(const SatGraph& graph) : g_(graph), citten_(citten_init()) {}
  ~PairSolver() { citten_release(citten_); }
  PairSolver(const PairSolver&) = delete;
  PairSolver& operator=(const PairSolver&) = delete;

  // Returns the outcome; for a refutation the input literals are appended to `cex`.
  // A lower node whose job is not finished is encoded as it is; skipped() tells whether the
  // cone held one.
  SatOutcome solve(NodeId node, std::uint32_t conflict_limit, std::vector<Lit>& cex) {
    self_ = node;
    skipped_ = false;
    over_budget_ = false;
    map_.clear();
    inputs_.clear();
    clauses_.clear();
    variables_ = 0;
    gates_.clear();
    gates_.push_back({0, 0});  // variable 0 does not exist
    const int zero = ++variables_;
    gates_.push_back({0, -1});  // the constant
    clauses_.insert(clauses_.end(), {-zero, 0});
    map_.insert(0, zero);

    budget_ = static_cast<std::size_t>(conflict_limit) * kTicksPerConflict;
    const int a = encode(make_lit(node));
    const int b = a ? encode(g_.representative[node]) : 0;
    if (!a || !b) {
      stack_.clear();
      over_budget_ = true;
      return SatOutcome::kOpen;
    }
    if (a == b) return SatOutcome::kProved;
    // The miter: a != b. Without it when it always holds.
    if (a != -b) clauses_.insert(clauses_.end(), {a, b, 0, -a, -b, 0});
    int result = 0;
    citten_clear(citten_);
    for (std::size_t at = 0; at < clauses_.size();) {
      std::size_t end = at;
      while (clauses_[end]) ++end;
      citten_clause(citten_, end - at, clauses_.data() + at);
      at = end + 1;
    }
    citten_set_conflict_limit(citten_, conflict_limit);
    citten_set_ticks_limit(citten_, budget_);
    result = citten_solve(citten_);
    if (result == 20) return SatOutcome::kProved;
    if (result != 10) return SatOutcome::kOpen;
    justify_model(a, b, cex);
    return SatOutcome::kRefuted;
  }

 private:
  static int signed_literal(int literal, Lit lit) { return lit_is_complement(lit) ? -literal : literal; }

  // The inputs that the model needs for a != b: from the two roots down, an AND at one
  // needs both fanins, an AND at zero one fanin at zero. The other inputs of the cone are
  // left out of the counterexample, so that the simulation gives them random values.
  void justify_model(int a, int b, std::vector<Lit>& cex) {
    const auto value = [&](int lit) { return citten_signed_value(citten_, lit) > 0; };
    marks_.assign(gates_.size(), 0);
    stack_.clear();
    const auto need = [&](int lit) {
      const auto v = static_cast<std::size_t>(std::abs(lit));
      if (!marks_[v]) {
        marks_[v] = 1;
        stack_.push_back(static_cast<NodeId>(v));
      }
    };
    need(a);
    need(b);
    while (!stack_.empty()) {
      const auto v = static_cast<int>(stack_.back());
      stack_.pop_back();
      const auto [x, y] = gates_[v];
      if (x == 0) {
        if (y > 0) cex.push_back(make_lit(static_cast<NodeId>(y), value(v)));
        continue;
      }
      if (value(v)) {
        need(x);
        need(y);
      } else if (!value(x)) {
        // Prefer a fanin at zero that is needed already.
        if (!value(y) && marks_[std::abs(y)] && !marks_[std::abs(x)]) need(y);
        else need(x);
      } else {
        need(y);
      }
    }
  }

  // The solver literal of `lit`, encoding the cone below it first. Iterative: cones are
  // thousands of levels deep on some graphs.
  int encode(Lit lit) {
    stack_.push_back(lit_id(lit));
    while (!stack_.empty()) {
      if (clauses_.size() > budget_) return 0;
      const NodeId node = stack_.back();
      if (map_.find(node)) {
        stack_.pop_back();
        continue;
      }
      if (node < g_.first_and) {
        map_.insert(node, ++variables_);
        gates_.push_back({0, static_cast<int>(node)});
        inputs_.push_back(node);
        stack_.pop_back();
        continue;
      }
      const auto state = g_.state[node].load(std::memory_order_acquire);
      // A lower job not finished yet.
      if (state == SatNode::kJob && node != self_) skipped_ = true;
      if (state == SatNode::kMerged) {
        // A proven merge: the node is its representative, which is lower.
        const Lit target = g_.representative[node];
        const int known = map_.find(lit_id(target));
        if (!known) {
          stack_.push_back(lit_id(target));
          continue;
        }
        map_.insert(node, signed_literal(known, target));
        stack_.pop_back();
        continue;
      }
      const Lit left = g_.fanin0[node], right = g_.fanin1[node];
      const int l = map_.find(lit_id(left)), r = map_.find(lit_id(right));
      if (!l || !r) {
        if (!l) stack_.push_back(lit_id(left));
        if (!r) stack_.push_back(lit_id(right));
        continue;
      }
      const int v = ++variables_, x = signed_literal(l, left), y = signed_literal(r, right);
      // v = x & y. After substitution both fanins can be one variable.
      if (x == y) clauses_.insert(clauses_.end(), {-v, x, 0, v, -x, 0});
      else if (x == -y) clauses_.insert(clauses_.end(), {-v, 0});
      else clauses_.insert(clauses_.end(), {-v, x, 0, -v, y, 0, v, -x, -y, 0});
      gates_.push_back({x, y});
      map_.insert(node, v);
      stack_.pop_back();
    }
    return signed_literal(map_.find(lit_id(lit)), lit);
  }

  const SatGraph& g_;
  citten* citten_;
  LiteralMap map_;
  std::vector<NodeId> stack_, inputs_;
  std::vector<int> clauses_;
  std::vector<std::pair<int, int>> gates_;  // per variable: AND fanins, or {0, input} / {0, -1}
  std::vector<std::uint8_t> marks_;
  int variables_ = 0;
  NodeId self_ = 0;
  std::size_t budget_ = 0;
  bool skipped_ = false;
  bool over_budget_ = false;

 public:
  bool skipped() const { return skipped_; }
  // Whether the encoding passed the budget, before the solver ran.
  bool over_budget() const { return over_budget_; }
};

}  // namespace

struct SatStage::State {
  State(const SatGraph& g, std::span<const NodeId> j, std::uint32_t limit)
      : graph(g), jobs(j), conflict_limit(limit), outcome(j.size()), cex(j.size()) {}

  const SatGraph& graph;
  std::span<const NodeId> jobs;
  std::uint32_t conflict_limit;
  std::vector<std::atomic<SatOutcome>> outcome;
  std::vector<std::vector<Lit>> cex;
  std::atomic<std::size_t> next{0};
  std::vector<std::jthread> workers;

  std::mutex mutex;
  std::condition_variable changed, settled_all;
  std::vector<std::uint32_t> refuted;  // since the last take_refuted()
  std::size_t done = 0;
  // Jobs past the first pass: done, or put off to the second because the conflict limit
  // ended them after their encoding passed over an unfinished lower job.
  std::size_t settled = 0;
  std::vector<std::uint32_t> retry;
  bool retry_sorted = false;
  std::atomic<std::size_t> next_retry{0};

  void settle_locked() {
    if (++settled == jobs.size()) settled_all.notify_all();
  }

  void finish(std::size_t job, SatOutcome result, bool first_pass) {
    const NodeId node = jobs[job];
    outcome[job].store(result, std::memory_order_release);
    // The node of a second-pass job stays kJob: the second pass encodes against the merges
    // of the first alone, so its pairs do not depend on one another.
    if (first_pass)
      graph.state[node].store(result == SatOutcome::kProved ? SatNode::kMerged : SatNode::kPlain,
                              std::memory_order_release);
    std::lock_guard lock(mutex);
    ++done;
    if (first_pass) settle_locked();
    if (result == SatOutcome::kRefuted) refuted.push_back(static_cast<std::uint32_t>(job));
    if (result == SatOutcome::kRefuted || done == jobs.size()) changed.notify_one();
  }

  void work() {
    PairSolver solver(graph);
    // First pass: no waiting. Every outcome but the limit is final whatever the encoding
    // passed over: UNSAT is a proof and SAT a counterexample.
    for (;;) {
      const auto job = next.fetch_add(1, std::memory_order_relaxed);
      if (job >= jobs.size()) break;
      auto expected = SatOutcome::kWaiting;
      if (!outcome[job].compare_exchange_strong(expected, SatOutcome::kRunning)) continue;
      const auto result = solver.solve(jobs[job], conflict_limit, cex[job]);
      // A cone past the encoding budget is not tried again: on every graph measured, none
      // of them fit the budget with the merges of the first pass, and each try costs the
      // encoding of the whole budget.
      if (result == SatOutcome::kOpen && solver.skipped() && !solver.over_budget()) {
        std::lock_guard lock(mutex);
        retry.push_back(static_cast<std::uint32_t>(job));
        settle_locked();
        continue;
      }
      finish(job, result, true);
    }
    // Second pass: these pairs see every merge of the first pass.
    {
      std::unique_lock lock(mutex);
      settled_all.wait(lock, [&] { return settled == jobs.size(); });
      if (!retry_sorted) {
        std::ranges::sort(retry);
        retry_sorted = true;
      }
    }
    for (;;) {
      const auto i = next_retry.fetch_add(1, std::memory_order_relaxed);
      if (i >= retry.size()) return;
      const auto job = retry[i];
      cex[job].clear();
      finish(job, solver.solve(jobs[job], conflict_limit, cex[job]), false);
    }
  }
};

SatStage::SatStage(const SatGraph& graph, std::span<const NodeId> jobs, unsigned threads,
                   std::uint32_t conflict_limit)
    : state_(std::make_unique<State>(graph, jobs, conflict_limit)) {
  threads = std::max(1u, std::min<unsigned>(threads, static_cast<unsigned>(jobs.size())));
  state_->workers.reserve(threads);
  for (unsigned t = 0; t < threads; ++t) state_->workers.emplace_back([s = state_.get()] { s->work(); });
}

SatStage::~SatStage() {
  state_->workers.clear();  // join before the state goes
}

bool SatStage::wait() {
  auto& s = *state_;
  std::unique_lock lock(s.mutex);
  s.changed.wait(lock, [&] { return !s.refuted.empty() || s.done == s.jobs.size(); });
  return s.done == s.jobs.size();
}

void SatStage::take_refuted(std::vector<std::uint32_t>& jobs) {
  std::lock_guard lock(state_->mutex);
  jobs.insert(jobs.end(), state_->refuted.begin(), state_->refuted.end());
  state_->refuted.clear();
}

bool SatStage::cancel(std::size_t job) {
  auto& s = *state_;
  auto expected = SatOutcome::kWaiting;
  if (!s.outcome[job].compare_exchange_strong(expected, SatOutcome::kCancelled)) return false;
  s.graph.state[s.jobs[job]].store(SatNode::kPlain, std::memory_order_release);
  std::lock_guard lock(s.mutex);
  s.settle_locked();
  if (++s.done == s.jobs.size()) s.changed.notify_one();
  return true;
}

bool SatStage::all_taken() const { return state_->next.load() >= state_->jobs.size(); }

bool SatStage::finished() const {
  std::lock_guard lock(state_->mutex);
  return state_->done == state_->jobs.size();
}

SatOutcome SatStage::outcome(std::size_t job) const {
  return state_->outcome[job].load(std::memory_order_acquire);
}

std::span<const Lit> SatStage::counterexample(std::size_t job) const { return state_->cex[job]; }

}  // namespace aig::gpu::detail
