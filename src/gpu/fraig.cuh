// Device buffers of the fraig pass. They live for one command and are discarded at its end.
#pragma once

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
  // Counterexample patterns kept for the next round, and which candidate fills each new one.
  WordBuffer patterns, owners;
  std::uint32_t pattern_count = 0;
  // Counterexamples of the SAT stage, uploaded for one simulation: record offsets, then the
  // input literals. The host keeps those stored for the later rounds of the command.
  WordBuffer sat_patterns;
  // The candidates the SAT stage works on: their keys, indices, nodes and states.
  WordBuffer open;
  // The proved and the open candidates with their representatives, for the host.
  WordBuffer pairs;
  std::vector<std::uint32_t> sat_offsets{0};
  std::vector<Lit> sat_literals;

  std::size_t bytes() const {
    return signatures.bytes() + representative.bytes() + candidates.bytes() + status.bytes() +
           scan.bytes() + patterns.bytes() + owners.bytes() + sat_patterns.bytes() + open.bytes() + pairs.bytes();
  }
  Status discard() {
    pattern_count = 0;
    sat_offsets.assign(1, 0);
    sat_literals = {};
    for (auto* buffer : {&signatures, &representative, &candidates, &status, &scan, &patterns,
                         &owners, &sat_patterns, &open, &pairs}) {
      if (auto status = buffer->discard(); !status) return status;
    }
    return {};
  }
};

}  // namespace aig::gpu::detail
