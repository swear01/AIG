// Device buffers of the sopbalance pass. The per-node arrays live for one command; the
// sum-of-products table is built once and kept.
#pragma once

#include "gpu/rewrite.hpp"

namespace aig::gpu::detail {

struct SopBalance {
  // One entry per 4-input truth table: its irredundant cover, one cube per byte.
  WordBuffer table;
  // Per node: arrival and area flow of the fastest structures, the required times of the
  // two covers, arrival and area flow of the recovered cover, the uses still to visit in a
  // reverse walk, and the choices. Then the counters of the walks.
  WordBuffer nodes;

  std::size_t bytes() const { return table.bytes() + nodes.bytes(); }
  Status discard() { return nodes.discard(); }
  Status discard_all() {
    if (auto status = table.discard(); !status) return status;
    return nodes.discard();
  }
};

}  // namespace aig::gpu::detail
