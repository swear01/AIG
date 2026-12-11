// The SAT stage of the GPU fraig pass: the one part of `fraig` that runs on the CPU.
//
// A candidate pair that the device leaves open is encoded over the transitive fan-in cone of
// both nodes, down to the primary inputs, and solved by citten, the small CDCL solver of
// CaDiCaL, under a conflict limit. Nodes already proven equal to their representative are
// encoded as that representative, so the cone is the cone of the graph with those merges
// applied. Every such merge is a proven global equality, so the encoding keeps the functions
// of the two roots, and
//   - UNSAT proves the two nodes equal for every input value;
//   - SAT gives values of primary inputs, a real counterexample;
//   - the conflict limit leaves the pair open.
#pragma once

#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <vector>

#include "aig/aig.hpp"

namespace aig::gpu::detail {

// What a node is to the encoding. The stage writes kMerged or kEnded over kJob when the job
// of the node ends; kEnded is encoded like kPlain.
enum class SatNode : std::uint8_t { kPlain, kMerged, kJob, kEnded };

// Host copies of what the encoding reads, one entry per node.
struct SatGraph {
  std::span<const Lit> fanin0, fanin1;
  std::span<const Lit> representative;  // the candidate's representative literal
  std::span<std::atomic<SatNode>> state;
  NodeId first_and = 0;
};

enum class SatOutcome : std::uint8_t { kWaiting, kRunning, kProved, kRefuted, kOpen, kCancelled };

// Solves "node == representative[node]" for the nodes of `jobs`, given in (level, ID) order,
// on `threads` CPU threads, each with its own solver, one pair per job. The threads start at
// construction and are joined at destruction.
//
// A pair starts at a tenth of the conflict limit. Left open, it runs again at once, encoded
// anew, at ten times that, up to the limit, provided some pair has been proved at its limit
// with more than a tenth of the limit's ticks; else it is parked until every thread is done
// and then goes on or stays open by the same test.
//
// A job encodes the cone of its pair with every merge proven so far applied, and a lower node
// whose job is not finished as it is. Either encoding keeps the functions of the two roots,
// so UNSAT and SAT are final. A job that reaches the conflict limit after passing over such a
// node runs again once every job has had its first try, against the merges of the first pass;
// one whose encoding passed the work budget does not.
//
// The jobs with one representative form a class; its highest member is its head. Once a
// member is refuted by inputs that also separate every other member in its cone, and the
// members' call sizes say the head's call would beat the members still waiting, the head runs
// next, on CaDiCaL, with the limits of one call per waiting member. Until it is back, the
// waiting members of a class with no proved member are held back, so that its
// counterexample can cancel them.
// Which pairs reach the limit can depend on timing; the others are decided by their
// functions alone.
inline constexpr std::uint8_t kKnownOpen = 1, kKnownOverBudget = 2;

// The CPUs the process may run on: the count of its affinity mask.
unsigned available_cpus();
// The SAT threads for a request of `requested` (0: no request): at most available_cpus().
unsigned sat_threads(unsigned requested);

class SatStage {
 public:
  // `known_open` marks, per job, a pair the round before left open: kKnownOpen runs at the
  // first level only; kKnownOverBudget, whose encoding passed the literal budget, stays open
  // without a call.
  // `near_limit` counts, per limit, the proofs near it, from the rounds before; the stage adds
  // its own when it ends. Empty on the first round.
  SatStage(const SatGraph& graph, std::span<const NodeId> jobs,
           std::span<const std::uint8_t> known_open, unsigned threads, std::uint32_t conflict_limit,
           std::vector<std::uint32_t>& near_limit);
  ~SatStage();
  SatStage(const SatStage&) = delete;
  SatStage& operator=(const SatStage&) = delete;

  // Waits until solving ends or a job was refuted since the last take_refuted().
  // Returns whether solving ended, including on failure.
  bool wait();
  // Appends the jobs refuted since the last call.
  void take_refuted(std::vector<std::uint32_t>& jobs);
  // Ends a job that no thread has taken yet, for a pair a simulated counterexample refutes.
  bool cancel(std::size_t job);
  bool all_taken() const;
  // Solving ends when every job is done or a worker fails.
  bool finished() const;
  // Joins all workers and returns any failure before results are used.
  std::exception_ptr join();
  // Class heads run ahead of their members.
  std::uint32_t heads() const;
  // Calls of the levels after the first.
  std::uint32_t escalated() const;

  SatOutcome outcome(std::size_t job) const;
  // For an open job: whether its encoding passed the literal budget.
  bool over_budget(std::size_t job) const;
  std::span<const Lit> counterexample(std::size_t job) const;  // input literals, value in bit 0

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace aig::gpu::detail
