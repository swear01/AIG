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
#include <memory>
#include <span>
#include <vector>

#include "aig/aig.hpp"

namespace aig::gpu::detail {

// What a node is to the encoding. The stage writes kMerged or kPlain over kJob when the job
// of the node ends.
enum class SatNode : std::uint8_t { kPlain, kMerged, kJob };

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
// A job encodes the cone of its pair with every merge proven so far applied, and a lower node
// whose job is not finished as it is. Either encoding keeps the functions of the two roots,
// so UNSAT and SAT are final. A job that reaches the conflict limit after passing over such a
// node runs again once every job has had its first try, against the merges of the first pass;
// one whose encoding passed the work budget does not.
// Which pairs reach the limit can depend on timing; the others are decided by their
// functions alone.
class SatStage {
 public:
  SatStage(const SatGraph& graph, std::span<const NodeId> jobs, unsigned threads,
           std::uint32_t conflict_limit);
  ~SatStage();
  SatStage(const SatStage&) = delete;
  SatStage& operator=(const SatStage&) = delete;

  // Waits until every job is done or a job was refuted since the last take_refuted().
  // Returns whether every job is done.
  bool wait();
  // Appends the jobs refuted since the last call.
  void take_refuted(std::vector<std::uint32_t>& jobs);
  // Ends a job that no thread has taken yet, for a pair a simulated counterexample refutes.
  bool cancel(std::size_t job);
  // Whether a thread has taken every job, and whether every job is done.
  bool all_taken() const;
  bool finished() const;

  SatOutcome outcome(std::size_t job) const;
  std::span<const Lit> counterexample(std::size_t job) const;  // input literals, value in bit 0

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace aig::gpu::detail
