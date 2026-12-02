#pragma once

#include <cuda/atomic>

#include "internal.cuh"

namespace aig::gpu::detail {

using DeviceAtomic = cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device>;

constexpr std::uint32_t tile_blocks(std::uint32_t count) {
  constexpr std::uint32_t kTileWorkers = 128;
  const auto tiles = blocks(count);
  return tiles == 0 ? 1 : (tiles < kTileWorkers ? tiles : kTileWorkers);
}

// A block claims its tile only once it is running. A dependency in an older
// tile therefore cannot wait on a block that has yet to be scheduled.
template <bool Reverse, class Step>
__device__ void tile_traverse(NodeId node_count, NodeId first_and,
                              std::uint32_t* next_tile, Step step) {
  __shared__ std::uint32_t tile;
  const auto count = node_count - first_and;
  const auto tiles = blocks(count);
  for (;;) {
    if (threadIdx.x == 0) tile = atomicAdd(next_tile, 1u);
    __syncthreads();
    if (tile >= tiles) return;
    const auto offset = tile * kBlockSize + threadIdx.x;
    bool done = offset >= count;
    do {
      if (!done) {
        const NodeId node = Reverse ? node_count - 1 - offset : first_and + offset;
        done = step(node);
      }
    } while (__syncthreads_or(!done));
  }
}

}  // namespace aig::gpu::detail
