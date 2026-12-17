#pragma once

#include "internal.cuh"

namespace aig::gpu::detail {

// Only holes lack a count. Constants and PIs can have both AND and PO uses.
static __global__ void copy_live_fanout(const Lit* first, const std::uint32_t* fanout,
                                        NodeId first_and, std::uint32_t count,
                                        std::uint32_t* uses) {
  const auto node = thread_index();
  if (node >= count) return;
  uses[node] = node < first_and || first[node] != kLitInvalid ? fanout[node] : 0;
}

__device__ inline void remove_output(std::uint32_t* uses, NodeId node) {
  const auto peers = __match_any_sync(__activemask(), node);
  if ((threadIdx.x & 31u) == __ffs(peers) - 1) atomicSub(uses + node, __popc(peers));
}

}  // namespace aig::gpu::detail
