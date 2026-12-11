// Device buffers of the fraig pass. They live for one command and are discarded at its end.
#pragma once

#include <utility>
#include <vector>

#include "gpu/rewrite.hpp"

namespace aig::gpu::detail {

struct Fraig {
  // One signature per node. The simulation words and the class table are in the
  // evaluator's candidate buffer.
  WordBuffer signatures;
  // The representative literal of every node.
  WordBuffer representative;
  // Candidate nodes, their proof status and the scan that lists them.
  WordBuffer candidates, status, scan;
  // The counterexamples the window proof of a round stores, and which candidate fills each.
  WordBuffer patterns, owners;
  // Counterexamples uploaded for simulation: record offsets, then the input literals.
  WordBuffer sat_patterns;
  // Scratch of the packing of the stored counterexamples: the input rows, the sweep state.
  WordBuffer pack_rows, pack_state;
  // The candidates the SAT stage works on: their keys, indices, nodes and states.
  WordBuffer open;
  // The proved and the open candidates with their representatives, for the host.
  WordBuffer pairs;
  // The counterexamples a round found but did not simulate, kept on the host for the next.
  std::vector<std::uint32_t> sat_offsets{0};
  std::vector<Lit> sat_literals;
  // The pairs the SAT stage of the last round left open, carried to the graph its commit
  // built. The next round runs them at the first level only, or not at all when their
  // encoding passed the literal budget.
  struct OpenPair {
    NodeId node;
    Lit representative;
    bool over_budget;
  };
  std::vector<OpenPair> open_pairs;
  // Per conflict limit of the SAT stage, the proofs near it in the rounds so far.
  std::vector<std::uint32_t> near_limit;
  // Signatures are folded from every sweep of the command, each with its own number, and
  // carried across the commits. `signatures_valid` says they describe the current graph with
  // every counterexample folded in but the kept ones.
  WordBuffer carried;  // the signatures of the next graph, during a transfer
  std::uint32_t next_sweep = 0;
  bool signatures_valid = false;

  std::size_t bytes() const {
    return signatures.bytes() + carried.bytes() + representative.bytes() + candidates.bytes() + status.bytes() +
           scan.bytes() + patterns.bytes() + owners.bytes() + sat_patterns.bytes() +
           pack_rows.bytes() + pack_state.bytes() + open.bytes() + pairs.bytes();
  }
  Status discard() {
    next_sweep = 0;
    signatures_valid = false;
    sat_offsets.assign(1, 0);
    sat_literals = {};
    open_pairs = {};
    near_limit = {};
    for (auto* buffer : {&signatures, &carried, &representative, &candidates, &status, &scan, &patterns,
                         &owners, &sat_patterns, &pack_rows, &pack_state, &open, &pairs}) {
      if (auto status = buffer->discard(); !status) return status;
    }
    return {};
  }
};

}  // namespace aig::gpu::detail
