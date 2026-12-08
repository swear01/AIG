// Device buffers of the fraig pass. They live for one command and are discarded at its end.
#pragma once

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

  std::size_t bytes() const {
    return signatures.bytes() + representative.bytes() + candidates.bytes() + status.bytes() +
           scan.bytes() + patterns.bytes() + owners.bytes();
  }
  Status discard() {
    pattern_count = 0;
    for (auto* buffer : {&signatures, &representative, &candidates, &status, &scan, &patterns,
                         &owners}) {
      if (auto status = buffer->discard(); !status) return status;
    }
    return {};
  }
};

}  // namespace aig::gpu::detail
