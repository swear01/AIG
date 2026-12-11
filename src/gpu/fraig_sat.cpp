#include "fraig_sat.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <condition_variable>
#include <mutex>
#include <functional>
#include <memory>
#include <queue>
#include <deque>
#include <thread>

#include <cerrno>
#include <sched.h>

#include "cadical.hpp"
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

// The work one call may do: the solver's ticks, at most this many per conflict of the
// limit, and the literals of its clauses, at most kLiteralBudget whatever the limit. A
// conflict on a cone of a few thousand nodes costs about a thousand ticks; on a cone of most
// of a deep graph, one decision costs more. The literal budget does not grow with the
// conflict limit: an encoding past a million literals rarely ends within any limit (on
// oski15a08b00s-comb a larger budget only spends longer encoding the same open pairs),
// while the pairs of 6s163-comb that need more than a million ticks are small cones.
// CaDiCaL, for class heads, has no ticks limit; their stop rule bounds them instead.
constexpr std::size_t kTicksPerConflict = 1000;
constexpr std::size_t kLiteralBudget = 1'000'000;

class PairSolver {
 public:
  explicit PairSolver(const SatGraph& graph) : g_(graph), citten_(citten_init()) {}
  ~PairSolver() { citten_release(citten_); }
  PairSolver(const PairSolver&) = delete;
  PairSolver& operator=(const PairSolver&) = delete;

  // Returns the outcome; for a refutation the input literals are appended to `cex`.
  // A lower node whose job is not finished is encoded as it is; skipped() tells whether the
  // cone held one. A call for a class head (`stop` given) runs on CaDiCaL instead of
  // citten, with the literal budget and the conflict limit `calls` times those of one call,
  // and ends as open once `stop` asks.
  SatOutcome solve(NodeId node, std::uint32_t conflict_limit, std::vector<Lit>& cex,
                   std::uint64_t calls = 1, CaDiCaL::Terminator* stop = nullptr) {
    stop_ = stop;
    // A head's clauses go to CaDiCaL as they come, so that a cone of most of the graph is
    // not buffered first. The solver goes with the call.
    if (stop) head_ = std::make_unique<CaDiCaL::Solver>();
    ticks_used_ = 0;
    const auto result = run(node, conflict_limit, cex, calls);
    head_.reset();
    return result;
  }


 private:
  SatOutcome run(NodeId node, std::uint32_t conflict_limit, std::vector<Lit>& cex,
                 std::uint64_t calls) {
    self_ = node;
    skipped_ = false;
    nested_.clear();
    closed_ = false;
    over_budget_ = false;
    map_.clear();
    inputs_.clear();
    clauses_.clear();
    flushed_ = 0;
    variables_ = 0;
    gates_.clear();
    gates_.push_back({0, 0});  // variable 0 does not exist
    const int zero = ++variables_;
    gates_.push_back({0, -1});  // the constant
    clauses_.insert(clauses_.end(), {-zero, 0});
    map_.insert(0, zero);

    const std::uint64_t conflicts =
        std::min<std::uint64_t>(std::uint64_t{conflict_limit} * calls, INT32_MAX);
    budget_ = static_cast<std::size_t>(std::min<std::uint64_t>(calls, INT32_MAX) * kLiteralBudget);
    ticks_ = static_cast<std::size_t>(conflicts * kTicksPerConflict);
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
    if (head_) return solve_head(*head_, a, b, conflicts, cex);
    citten_clear(citten_);
    for (std::size_t at = 0; at < clauses_.size();) {
      std::size_t end = at;
      while (clauses_[end]) ++end;
      citten_clause(citten_, end - at, clauses_.data() + at);
      at = end + 1;
    }
    citten_set_conflict_limit(citten_, conflicts);
    citten_set_ticks_limit(citten_, ticks_);
    const auto ticks = citten_current_ticks(citten_);
    const int result = citten_solve(citten_);
    ticks_used_ = citten_current_ticks(citten_) - ticks;
    if (result == 20) return SatOutcome::kProved;
    if (result != 10) return SatOutcome::kOpen;
    const auto value = [&](int lit) { return citten_signed_value(citten_, lit) > 0; };
    closed_ = !nested_.empty();
    for (const auto& [v, target] : nested_) {
      // The representative is in the cone: it is this pair's own.
      const int t = signed_literal(map_.find(lit_id(target)), target);
      if (value(v) == value(t)) closed_ = false;
    }
    justify_model(a, b, cex, value);
    return SatOutcome::kRefuted;
  }

  static int signed_literal(int literal, Lit lit) { return lit_is_complement(lit) ? -literal : literal; }

  // A class head on CaDiCaL. Its cone can span most of a deep graph, where citten, without
  // restarts and starting from its saved phases, can spend seconds: on oski15a08b00s-comb a
  // head of 830 thousand variables that CaDiCaL satisfies before its first conflict, by its
  // first guess (variables false in order of creation, the inputs first).
  SatOutcome solve_head(CaDiCaL::Solver& solver, int a, int b, std::uint64_t conflicts,
                        std::vector<Lit>& cex) {
    flush();
    solver.limit("conflicts", static_cast<int>(conflicts));
    solver.connect_terminator(stop_);
    const int result = solver.solve();
    solver.disconnect_terminator();
    if (result == 20) return SatOutcome::kProved;
    if (result != 10) return SatOutcome::kOpen;
    // val() gives the literal when it is true and its negation otherwise.
    justify_model(a, b, cex, [&](int lit) { return solver.val(lit) == lit; });
    return SatOutcome::kRefuted;
  }

  // The inputs that the model needs for a != b: from the two roots down, an AND at one
  // needs both fanins, an AND at zero one fanin at zero. The other inputs of the cone are
  // left out of the counterexample, so that the simulation gives them random values.
  template <class Value>
  void justify_model(int a, int b, std::vector<Lit>& cex, Value value) {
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
    for (std::size_t step = 1; !stack_.empty(); ++step) {
      if (flushed_ + clauses_.size() > budget_) return 0;
      if (head_ && clauses_.size() >= kFlush) flush();
      if (stop_ && step % 4096 == 0 && stop_->terminate()) return 0;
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
      // Another candidate of the same class in the cone, finished or not.
      if (!head_ && (state == SatNode::kJob || state == SatNode::kEnded) && node != self_ &&
          lit_id(g_.representative[node]) == lit_id(g_.representative[self_]))
        nested_.push_back({v, g_.representative[node]});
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
  LiteralMap map_;
  citten* citten_;
  std::vector<NodeId> stack_, inputs_;
  std::vector<int> clauses_;
  std::vector<std::pair<int, int>> gates_;  // per variable: AND fanins, or {0, input} / {0, -1}
  std::vector<std::uint8_t> marks_;
  int variables_ = 0;
  NodeId self_ = 0;
  std::size_t budget_ = 0, ticks_ = 0;
  CaDiCaL::Terminator* stop_ = nullptr;
  std::unique_ptr<CaDiCaL::Solver> head_;
  std::size_t flushed_ = 0;  // literals already in head_
  // The clause literals buffered before they go to head_.
  static constexpr std::size_t kFlush = std::size_t{1} << 16;
  void flush() {
    for (const auto lit : clauses_) head_->add(lit);
    flushed_ += clauses_.size();
    clauses_.clear();
  }
  bool skipped_ = false;
  std::uint64_t ticks_used_ = 0;  // by the last citten call
  std::vector<std::pair<int, Lit>> nested_;  // variable and target of the class's other members
  bool closed_ = false;
  bool over_budget_ = false;

 public:
  bool skipped() const { return skipped_; }
  // For a refutation: whether the cone held other members of the class (candidates with
  // the same representative) and the counterexample separates each of them from it too.
  bool closed() const { return closed_; }
  int vars() const { return variables_; }
  // The solver ticks of the last call, 0 when it ran no citten.
  std::uint64_t ticks_used() const { return ticks_used_; }
  // Whether the encoding passed the budget, before the solver ran.
  bool over_budget() const { return over_budget_; }
};

}  // namespace

// The conflict limit of the first level: a tenth of the limit, at least one.
static std::uint32_t first_limit(std::uint32_t limit) { return std::max<std::uint32_t>(1, limit / 10); }

struct SatStage::State {
  State(const SatGraph& g, std::span<const NodeId> j, std::span<const std::uint8_t> known,
        unsigned t, std::uint32_t limit, std::vector<std::uint32_t>& evidence)
      : graph(g), jobs(j), known_open(known), threads(t), top_limit(limit),
        outcome(j.size()), cex(j.size()), over_budget(j.size(), 0), job_level(j.size(), 0) {
    for (std::uint64_t at = first_limit(limit); at < limit; at *= 10)
      limits.push_back(static_cast<std::uint32_t>(at));
    limits.push_back(limit);
    near_limit = std::make_unique<std::atomic<std::uint32_t>[]>(limits.size());
    // A proof near a limit in an earlier round of the command counts too: the pairs of a
    // graph need about the same work from round to round.
    evidence.resize(limits.size(), 0);
    for (std::size_t l = 0; l < limits.size(); ++l) near_limit[l] = evidence[l];
    carried = &evidence;
    // The classes of more than one job, and their heads: the highest member, which is the
    // last job of the class since the jobs are in (level, ID) order.
    class_of.assign(jobs.size(), kNoClass);
    std::vector<std::pair<NodeId, std::uint32_t>> by_target(jobs.size());
    for (std::size_t k = 0; k < jobs.size(); ++k)
      by_target[k] = {lit_id(graph.representative[jobs[k]]), static_cast<std::uint32_t>(k)};
    std::ranges::sort(by_target);
    for (std::size_t at = 0; at < by_target.size();) {
      auto end = at + 1;
      while (end < by_target.size() && by_target[end].first == by_target[at].first) ++end;
      if (end - at > 1) {
        const auto c = static_cast<std::uint32_t>(heads.size());
        for (auto k = at; k < end; ++k) class_of[by_target[k].second] = c;
        heads.push_back(by_target[end - 1].second);
      }
      at = end;
    }
    probe_state = std::make_unique<std::atomic<std::uint8_t>[]>(heads.size());
    waiting_members = std::make_unique<std::atomic<std::uint32_t>[]>(heads.size());
    proved_members = std::make_unique<std::atomic<std::uint32_t>[]>(heads.size());
    cost = std::make_unique<Cost[]>(heads.size());
    for (std::size_t k = 0; k < jobs.size(); ++k)
      if (class_of[k] != kNoClass && heads[class_of[k]] != k) ++waiting_members[class_of[k]];
  }
  static constexpr std::uint32_t kNoClass = ~0u;
  // Of a class head: not asked for, asked for, out, back.
  static constexpr std::uint8_t kNoProbe = 0, kAsked = 1, kOut = 2, kBack = 3;

  const SatGraph& graph;
  std::span<const NodeId> jobs;
  std::span<const std::uint8_t> known_open;
  unsigned threads;
  // The limit given. Class heads run at it; the other calls escalate to it.
  std::uint32_t top_limit;
  std::vector<std::atomic<SatOutcome>> outcome;
  std::vector<std::vector<Lit>> cex;
  std::vector<std::uint8_t> over_budget;  // per job, written by the thread that ran it
  std::atomic<std::size_t> next{0};
  std::vector<std::jthread> workers;

  std::mutex mutex;
  std::condition_variable changed, settled_all, probed, round_done;
  std::exception_ptr failure;
  std::atomic<bool> failed{false};
  std::vector<std::uint32_t> refuted;  // since the last take_refuted()
  std::size_t done = 0;
  // Jobs past the first pass: done, or put off to the second because the conflict limit
  // ended them after their encoding passed over an unfinished lower job.
  std::size_t settled = 0;
  std::vector<std::uint32_t> retry;
  bool retry_sorted = false;
  std::atomic<std::size_t> next_retry{0};

  // Per job, its class among those of more than one job; per such class, its head, the state
  // of its probe, and its members other than the head that no thread has taken yet.
  std::vector<std::uint32_t> class_of, heads;
  std::unique_ptr<std::atomic<std::uint8_t>[]> probe_state;
  std::unique_ptr<std::atomic<std::uint32_t>[]> waiting_members, proved_members;
  // Per class, the size of its members' calls of the first pass.
  struct Cost {
    std::atomic<std::uint64_t> variables{0};
    std::atomic<std::uint32_t> calls{0};
  };
  std::unique_ptr<Cost[]> cost;
  // Members held back while their head is out, smallest job first.
  std::priority_queue<std::uint32_t, std::vector<std::uint32_t>, std::greater<>> deferred;
  // Classes whose head is asked for and not taken yet.
  std::deque<std::uint32_t> asked;
  std::atomic<std::size_t> asked_count{0};
  std::atomic<std::uint32_t> heads_tried{0};

  // Escalation. A call runs at the first limit, a tenth of the limit given. A pair it leaves
  // open runs again, encoded anew with the merges proved since, at ten times the limit, and
  // so on up to the limit given, while some pair has been proved at its limit with more than
  // a tenth of the limit's ticks: proofs that came near the limit suggest that some lie just
  // past it. Without such a proof yet, the pair is parked; once every thread is done, a
  // parked pair goes on if such a proof has come by then and stays open otherwise. A pair
  // goes on at once so that its proof simplifies the cones of the pairs above it. Not
  // escalated: a pair whose encoding passed the literal budget, which no conflict limit
  // changes, and a pair the round before left open.
  std::vector<std::uint32_t> limits;
  std::unique_ptr<std::atomic<std::uint32_t>[]> near_limit;  // per limit: proofs near it
  std::vector<std::uint32_t>* carried = nullptr;  // the counts kept for the next round
  std::vector<std::uint8_t> job_level;  // per job: the limit of its last call
  std::vector<std::uint32_t> parked, level_jobs;
  std::atomic<std::size_t> next_level_job{0};
  std::atomic<std::uint32_t> escalated{0};
  unsigned round = 0;
  unsigned round_arrivals = 0;

  bool stopping() const { return failed.load(std::memory_order_relaxed); }

  void fail(std::exception_ptr error) {
    std::lock_guard lock(mutex);
    if (!failure) failure = std::move(error);
    failed.store(true, std::memory_order_relaxed);
    changed.notify_one();
    settled_all.notify_all();
    probed.notify_all();
    round_done.notify_all();
  }

  // Runs `job` from limit `level` up. Returns its outcome; `park` tells whether it stopped
  // for want of a proof near its limit.
  SatOutcome escalate(PairSolver& solver, std::size_t job, std::uint32_t level, bool& park) {
    park = false;
    for (; !stopping(); ++level) {
      cex[job].clear();
      const auto result = solver.solve(jobs[job], limits[level], cex[job]);
      over_budget[job] = solver.over_budget();
      job_level[job] = static_cast<std::uint8_t>(level);
      if (level) escalated.fetch_add(1, std::memory_order_relaxed);
      if (result == SatOutcome::kProved &&
          solver.ticks_used() * 10 > std::uint64_t{limits[level]} * kTicksPerConflict)
        near_limit[level].fetch_add(1, std::memory_order_relaxed);
      if (result != SatOutcome::kOpen || over_budget[job] || known_open[job] ||
          level + 1 == limits.size())
        return result;
      if (!near_limit[level].load(std::memory_order_relaxed)) {
        park = true;
        return result;
      }
    }
    return SatOutcome::kOpen;
  }

  // Parks an open job. Not counted as done.
  void put_off(std::size_t job, bool first_pass) {
    outcome[job].store(SatOutcome::kOpen, std::memory_order_release);
    if (first_pass) graph.state[jobs[job]].store(SatNode::kEnded, std::memory_order_release);
    std::lock_guard lock(mutex);
    parked.push_back(static_cast<std::uint32_t>(job));
    if (first_pass) settle_locked();
  }

  // Once all workers arrive, release the parked jobs whose limit has proved a pair.
  // Failure wakes waiters even if some workers never arrive.
  bool next_round() {
    std::unique_lock lock(mutex);
    if (stopping()) return false;
    const auto current = round;
    if (++round_arrivals == threads) {
      resume_parked_locked();
      round_arrivals = 0;
      ++round;
      round_done.notify_all();
    } else {
      round_done.wait(lock, [&] { return stopping() || round != current; });
    }
    return !stopping() && !level_jobs.empty();
  }

  void resume_parked_locked() {
    level_jobs.clear();
    next_level_job.store(0, std::memory_order_relaxed);
    for (const auto job : parked) {
      if (near_limit[job_level[job]].load(std::memory_order_relaxed)) {
        level_jobs.push_back(job);
      } else {
        outcome[job].store(SatOutcome::kOpen, std::memory_order_release);
        ++done;
      }
    }
    parked.clear();
    std::ranges::sort(level_jobs);
    if (done == jobs.size()) changed.notify_one();
  }

  // Ends a head's call once every other member of its class is taken: nothing is left for
  // its counterexample to cancel.
  struct ProbeStop : CaDiCaL::Terminator {
    const std::atomic<std::uint32_t>* waiting = nullptr;
    const std::atomic<bool>* failed = nullptr;
    bool terminate() override {
      return failed->load(std::memory_order_relaxed) ||
             waiting->load(std::memory_order_relaxed) == 0;
    }
  };

  void settle_locked() {
    if (++settled == jobs.size()) settled_all.notify_all();
  }

  void finish(std::size_t job, SatOutcome result, bool first_pass) {
    const NodeId node = jobs[job];
    outcome[job].store(result, std::memory_order_release);
    // The node of a second-pass job stays kJob: the second pass encodes against the merges
    // of the first alone, so its pairs do not depend on one another.
    if (first_pass)
      graph.state[node].store(result == SatOutcome::kProved ? SatNode::kMerged : SatNode::kEnded,
                              std::memory_order_release);
    std::lock_guard lock(mutex);
    // A proved member releases the members held back for its class.
    if (result == SatOutcome::kProved && class_of[job] != kNoClass &&
        !proved_members[class_of[job]].fetch_add(1, std::memory_order_relaxed))
      probed.notify_all();
    ++done;
    if (first_pass) settle_locked();
    if (result == SatOutcome::kRefuted) refuted.push_back(static_cast<std::uint32_t>(job));
    if (result == SatOutcome::kRefuted || done == jobs.size()) changed.notify_one();
  }

  // Takes a job no thread holds.
  bool take(std::size_t job) {
    auto expected = SatOutcome::kWaiting;
    if (!outcome[job].compare_exchange_strong(expected, SatOutcome::kRunning)) return false;
    const auto c = class_of[job];
    if (c != kNoClass && heads[c] != job) waiting_members[c].fetch_sub(1, std::memory_order_relaxed);
    return true;
  }

  // A job of the first pass, once this thread holds it.
  void first_try(PairSolver& solver, std::size_t job) {
    if (known_open[job] == kKnownOverBudget) {
      over_budget[job] = 1;
      finish(job, SatOutcome::kOpen, true);
      return;
    }
    bool park = false;
    const auto result = escalate(solver, job, 0, park);
    const auto c = class_of[job];
    if (c != kNoClass && heads[c] != job) {
      cost[c].variables.fetch_add(static_cast<std::uint64_t>(solver.vars()), std::memory_order_relaxed);
      cost[c].calls.fetch_add(1, std::memory_order_relaxed);
    }
    if (result == SatOutcome::kRefuted && solver.closed() && c != kNoClass && heads[c] != job &&
        head_pays(c)) {
      auto expected = kNoProbe;
      if (probe_state[c].compare_exchange_strong(expected, kAsked)) {
        std::lock_guard lock(mutex);
        asked.push_back(c);
        asked_count.store(asked.size(), std::memory_order_release);
      }
    }
    // A cone past the encoding budget is not tried again: on every graph measured, none
    // of them fit the budget with the merges of the first pass, and each try costs the
    // encoding of the whole budget.
    if (park) {
      put_off(job, true);
      return;
    }
    if (result == SatOutcome::kOpen && solver.skipped() && !solver.over_budget()) {
      std::lock_guard lock(mutex);
      retry.push_back(static_cast<std::uint32_t>(job));
      settle_locked();
      return;
    }
    finish(job, result, true);
  }

  // The head of a class, ahead of its members. When the candidates of a class are not equal
  // to the representative and lie in one another's cones, the inputs that separate a high
  // member often separate the lower ones too: on oski15a08b00s-comb, members on a chain of
  // thousands of ANDs, each the AND of the one below. From the bottom, each member needs its
  // own call over an ever deeper cone; one counterexample of the head refutes them all. So
  // once a member is refuted with another member in its cone, the head goes next, beside the
  // first pass, with the limits of one call per member not taken yet. Its counterexample
  // cancels the members still waiting; once none is waiting, the head stops. A head left
  // open goes back to its place among the jobs. The members it releases may be taken before
  // its counterexample is simulated: a few calls, against 14,454 members cancelled on oski15a08b00s-comb.
  void probe(PairSolver& solver, std::uint32_t c) {
    const auto job = heads[c];
    // A head the round before left open runs as a job, at the first level or not at all.
    if (known_open[job] || !take(job)) {
      done_probing(c);
      return;
    }
    heads_tried.fetch_add(1, std::memory_order_relaxed);
    const auto calls = std::max<std::uint32_t>(1, waiting_members[c].load(std::memory_order_relaxed));
    ProbeStop stop;
    stop.waiting = &waiting_members[c];
    stop.failed = &failed;
    const auto result = solver.solve(jobs[job], top_limit, cex[job], calls, &stop);
    if (result != SatOutcome::kOpen) {
      finish(job, result, true);
    } else {
      cex[job].clear();
      outcome[job].store(SatOutcome::kWaiting);
    }
    done_probing(c);
    // The first pass may have passed its place while the head was out. Sequentially
    // consistent with the first pass's fetch_add and take(): a thread that fetched the place
    // and found the head out is seen here.
    if (result == SatOutcome::kOpen && next.load() > job && take(job))
      first_try(solver, job);
  }

  // Whether the head of class c may beat its members: its call, over a cone of at most
  // every node below it (IDs are topological), against the members not taken yet at the
  // mean size of the members' calls, spread over the threads. Both are counted in encoded
  // variables, not measured in time, so the choice does not depend on the machine's load.
  bool head_pays(std::uint32_t c) const {
    const double variables = static_cast<double>(cost[c].variables.load(std::memory_order_relaxed));
    const double calls = cost[c].calls.load(std::memory_order_relaxed);
    if (variables == 0 || calls == 0) return false;
    const double head = static_cast<double>(jobs[heads[c]]);
    const double members =
        variables / calls * waiting_members[c].load(std::memory_order_relaxed) / threads;
    return head < members;
  }

  void done_probing(std::uint32_t c) {
    std::lock_guard lock(mutex);
    probe_state[c].store(kBack, std::memory_order_release);
    probed.notify_all();
  }

  // A member to hold back: its head is out and no member of its class is proved yet.
  bool held_back(std::size_t job) const {
    const auto c = class_of[job];
    if (c == kNoClass || heads[c] == job) return false;
    const auto p = probe_state[c].load(std::memory_order_acquire);
    return (p == kAsked || p == kOut) && !proved_members[c].load(std::memory_order_relaxed);
  }

  // An asked-for head no thread has taken, or kNoClass.
  std::uint32_t asked_head() {
    if (!asked_count.load(std::memory_order_acquire)) return kNoClass;
    std::lock_guard lock(mutex);
    while (!asked.empty()) {
      const auto c = asked.front();
      asked.pop_front();
      asked_count.store(asked.size(), std::memory_order_release);
      auto expected = kAsked;
      if (probe_state[c].compare_exchange_strong(expected, kOut)) return c;
    }
    return kNoClass;
  }

  void work() {
    try {
      if (!stopping()) solve_jobs();
    } catch (...) {
      fail(std::current_exception());
    }
  }

  void solve_jobs() {
    PairSolver solver(graph);
    // First pass: no waiting. Every outcome but the limit is final whatever the encoding
    // passed over: UNSAT is a proof and SAT a counterexample.
    while (!stopping()) {
      if (const auto c = asked_head(); c != kNoClass) {
        probe(solver, c);
        continue;
      }
      const auto job = next.fetch_add(1);
      if (job >= jobs.size()) break;
      if (held_back(job)) {
        std::lock_guard lock(mutex);
        if (held_back(job)) {
          deferred.push(static_cast<std::uint32_t>(job));
          continue;
        }
      }
      if (take(job)) first_try(solver, job);
    }
    // The members held back, once their head is back. A thread still in the loop above may
    // add more; it takes them here itself.
    while (!stopping()) {
      if (const auto c = asked_head(); c != kNoClass) {
        probe(solver, c);
        continue;
      }
      std::uint32_t job = 0, own = kNoClass;
      {
        std::unique_lock lock(mutex);
        if (deferred.empty()) break;
        job = deferred.top();
        deferred.pop();
        // A head asked for but not taken: this thread takes it rather than wait for it.
        auto expected = kAsked;
        if (probe_state[class_of[job]].compare_exchange_strong(expected, kOut)) own = class_of[job];
        else probed.wait(lock, [&] { return stopping() || !held_back(job); });
        if (stopping()) return;
      }
      if (own != kNoClass) probe(solver, own);
      if (take(job)) first_try(solver, job);
    }
    // Second pass: these pairs see every merge of the first pass.
    {
      std::unique_lock lock(mutex);
      settled_all.wait(lock, [&] { return stopping() || settled == jobs.size(); });
      if (stopping()) return;
      if (!retry_sorted) {
        std::ranges::sort(retry);
        retry_sorted = true;
      }
    }
    while (!stopping()) {
      const auto i = next_retry.fetch_add(1, std::memory_order_relaxed);
      if (i >= retry.size()) break;
      const auto job = retry[i];
      cex[job].clear();
      bool park = false;
      const auto result = escalate(solver, job, 0, park);
      if (park) put_off(job, false);
      else finish(job, result, false);
    }
    // The parked pairs, in (level, ID) order, against every merge proved so far.
    while (next_round()) {
      while (!stopping()) {
        const auto i = next_level_job.fetch_add(1, std::memory_order_relaxed);
        if (i >= level_jobs.size()) break;
        const auto job = level_jobs[i];
        bool park = false;
        const auto result = escalate(solver, job, job_level[job] + 1u, park);
        if (park) {
          put_off(job, false);
          continue;
        }
        graph.state[jobs[job]].store(
            result == SatOutcome::kProved ? SatNode::kMerged : SatNode::kEnded,
            std::memory_order_release);
        finish(job, result, false);
      }
    }
  }
};

SatStage::SatStage(const SatGraph& graph, std::span<const NodeId> jobs,
                   std::span<const std::uint8_t> known_open, unsigned threads,
                   std::uint32_t conflict_limit, std::vector<std::uint32_t>& near_limit)
    : state_(nullptr) {
  threads = std::max(1u, std::min<unsigned>(threads, static_cast<unsigned>(jobs.size())));
  state_ = std::make_unique<State>(graph, jobs, known_open, threads, conflict_limit, near_limit);
  state_->workers.reserve(threads);
  auto& s = *state_;
  try {
    for (unsigned t = 0; t < threads; ++t) s.workers.emplace_back([&s] { s.work(); });
  } catch (...) {
    s.fail(std::current_exception());
  }
}

SatStage::~SatStage() {
  state_->workers.clear();  // join before the state goes
  for (std::size_t l = 0; l < state_->limits.size(); ++l)
    (*state_->carried)[l] = state_->near_limit[l].load();
}

bool SatStage::wait() {
  auto& s = *state_;
  std::unique_lock lock(s.mutex);
  s.changed.wait(lock, [&] { return s.stopping() || !s.refuted.empty() || s.done == s.jobs.size(); });
  return s.stopping() || s.done == s.jobs.size();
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
  s.graph.state[s.jobs[job]].store(SatNode::kEnded, std::memory_order_release);
  if (const auto c = s.class_of[job]; c != State::kNoClass && s.heads[c] != job)
    s.waiting_members[c].fetch_sub(1, std::memory_order_relaxed);
  std::lock_guard lock(s.mutex);
  s.settle_locked();
  if (++s.done == s.jobs.size()) s.changed.notify_one();
  return true;
}

bool SatStage::all_taken() const {
  if (state_->next.load() < state_->jobs.size()) return false;
  std::lock_guard lock(state_->mutex);
  return state_->deferred.empty();
}

std::uint32_t SatStage::heads() const { return state_->heads_tried.load(); }
std::uint32_t SatStage::escalated() const { return state_->escalated.load(); }

bool SatStage::finished() const {
  std::lock_guard lock(state_->mutex);
  return state_->stopping() || state_->done == state_->jobs.size();
}

std::exception_ptr SatStage::join() {
  state_->workers.clear();
  return state_->failure;
}

SatOutcome SatStage::outcome(std::size_t job) const {
  return state_->outcome[job].load(std::memory_order_acquire);
}

bool SatStage::over_budget(std::size_t job) const { return state_->over_budget[job]; }

std::span<const Lit> SatStage::counterexample(std::size_t job) const { return state_->cex[job]; }

unsigned available_cpus() {
  // The CPUs of the process's affinity mask, which taskset and cgroup cpusets narrow;
  // hardware_concurrency counts every online CPU.
  for (std::size_t cpus = CPU_SETSIZE; cpus <= (std::size_t{1} << 20); cpus *= 2) {
    cpu_set_t* mask = CPU_ALLOC(cpus);
    if (!mask) break;
    const std::size_t bytes = CPU_ALLOC_SIZE(cpus);
    CPU_ZERO_S(bytes, mask);
    const bool ok = sched_getaffinity(0, bytes, mask) == 0;
    const int count = ok ? CPU_COUNT_S(bytes, mask) : 0;
    CPU_FREE(mask);
    if (ok) return static_cast<unsigned>(std::max(1, count));
    if (errno != EINVAL) break;  // EINVAL: the mask is larger than `cpus`
  }
  return std::max(1u, std::thread::hardware_concurrency());
}

unsigned sat_threads(unsigned requested) {
  const unsigned allowed = available_cpus();
  return requested ? std::min(requested, allowed) : allowed;
}

}  // namespace aig::gpu::detail
