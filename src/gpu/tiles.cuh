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

// One block per SM until the graph has more than 8192 tiles (about 1.0M ANDs).
// Netcard (6279 tiles) got slower as soon as the grid left 128, because the
// extra residents claim later tiles and then spin on the earlier frontier.
// 6s163 (12723 tiles) is faster at 512, and graphs past 16384 tiles keep
// improving up to 1024 blocks (8 per SM on a 128-SM device) and then flatten.
inline std::uint32_t scaled_tile_blocks(std::uint32_t count) {
  const auto tiles = blocks(count);
  if (tiles <= 1) return 1;
  if (tiles <= 8192) return tiles < 128u ? tiles : 128u;
  if (tiles <= 16384) return 512u;
  return 1024u;
}

// Each resident warp claims a consecutive group independently. Dependencies
// in earlier groups already have a running warp, and a slow tree only holds
// up its own warp. All lanes stay in the vote, even in the partial last group.
template <bool Reverse, class Step>
__device__ void warp_traverse(NodeId node_count, NodeId first_and,
                              std::uint32_t* next_tile, Step step) {
  constexpr unsigned width = 32;
  static_assert(kBlockSize % width == 0);
  const auto count = node_count - first_and;
  const auto tiles = count / width + (count % width != 0);
  const auto lane = threadIdx.x % width;
  for (;;) {
    unsigned tile = 0;
    if (lane == 0) tile = atomicAdd(next_tile, 1u);
    tile = __shfl_sync(0xffffffffu, tile, 0);
    if (tile >= tiles) return;
    const auto offset = tile * width + lane;
    bool done = offset >= count;
    do {
      if (!done) done = step(Reverse ? node_count - 1 - offset : first_and + offset);
    } while (__any_sync(0xffffffffu, !done));
  }
}

// A block claims its tile only once it is running. A dependency in an older
// tile therefore cannot wait on a block that has yet to be scheduled.
template <bool Reverse, unsigned SweepWindow = 0, class Step>
__device__ void tile_traverse(NodeId node_count, NodeId first_and,
                              std::uint32_t* next_tile, Step step, std::uint32_t* fallback = nullptr) {
  __shared__ std::uint32_t tile;
  std::uint32_t observed = 0;
  __shared__ bool stalled;
  const auto count = node_count - first_and;
  const auto tiles = blocks(count);
  for (;;) {
    if (threadIdx.x == 0) {
      if constexpr (SweepWindow) {
        tile = DeviceAtomic(*fallback).load(cuda::memory_order_relaxed)
            ? tiles : atomicAdd(next_tile, 1u);
        observed = tile;
      } else {
        tile = atomicAdd(next_tile, 1u);
      }
    }
    __syncthreads();
    if (tile >= tiles) return;
    const auto offset = tile * kBlockSize + threadIdx.x;
    bool done = offset >= count;
    unsigned sweeps = 0;
    do {
      if (!done) {
        const NodeId node = Reverse ? node_count - 1 - offset : first_and + offset;
        done = step(node);
      }
      if constexpr (SweepWindow) {
        if (++sweeps == SweepWindow) {
          if (threadIdx.x == 0) {
            // Allow a waiting tile to continue as long as other workers
            // keep claiming work. Once all tiles are claimed, let them drain.
            constexpr unsigned kTilesPerWindow = kBlockSize / 4;
            const auto progress = DeviceAtomic(*next_tile).load(cuda::memory_order_relaxed);
            stalled = DeviceAtomic(*fallback).load(cuda::memory_order_relaxed) ||
                      (progress < tiles && progress - observed < kTilesPerWindow);
            if (stalled) atomicExch(fallback, 1u);
            observed = progress;
          }
          __syncthreads();
          if (stalled) return;
          sweeps = 0;
        }
      }
    } while (__syncthreads_or(!done));
  }
}

}  // namespace aig::gpu::detail
