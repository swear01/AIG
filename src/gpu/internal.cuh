#pragma once

#include <algorithm>
#include <span>

#include <cuda_runtime.h>

#include "gpu/analysis.hpp"

namespace aig::gpu::detail {

inline Status check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return {};
  return std::unexpected(std::string(operation) + ": " + cudaGetErrorString(status));
}

// Returns the pool memory that no buffer uses to the driver, after all device work is done.
cudaError_t trim_pool();

inline Status copy_and_wait(void* to, const void* from, std::size_t bytes,
                            cudaMemcpyKind kind, cudaStream_t stream) {
  if (auto status = check(cudaMemcpyAsync(to, from, bytes, kind, stream), "cudaMemcpyAsync");
      !status) return status;
  return check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}

inline constexpr std::uint32_t kBlockSize = 128;
// Two trades of time for memory apply from this many ANDs. Refactor stores compact claims
// sized by the candidates found and evaluates the winners a second time, and every commit
// ends by freeing the candidate and winner buffers and the refactor kernel scratch. Measured
// on a 4090 (resyn2, warm): applied to every graph, the first costs 5% at 3.7M ANDs and
// 11-23% below 0.2M, the second 7-17% between 0.5M and 4M; applied to none, the peak at
// 15M ANDs grows from 4.7 GiB to 11.5 GiB and by at least 0.5 GiB.
inline constexpr std::uint32_t kSparseCandidateAnds = 1u << 23;
// The refactor root kernels keep their large per-thread arrays in a device buffer and launch at
// most this many blocks per multiprocessor, each thread walking its share of the roots. On a
// 4090 three blocks evaluate as fast as one thread per root; two are slower on graphs of
// millions of ANDs and six are slower everywhere.
inline constexpr std::uint32_t kScratchBlocksPerProcessor = 3;
inline constexpr std::uint32_t kCutWarpWidth = 16;

// What the device can run at once. Rules that depend on how much independent work fills the
// device take these instead of fixed node counts.
struct DeviceFill {
  std::uint32_t processors = 0;
  // Threads resident across all multiprocessors.
  std::uint32_t resident_threads = 0;
  // Nodes that give every multiprocessor one block of the warp-per-node kernels.
  std::uint32_t block_nodes() const { return processors * (kBlockSize / 32); }
  // Roots that give every multiprocessor a block-size share of the warp-per-root evaluator
  // (several blocks per resident slot), so a launch is never a partial wave.
  std::uint32_t evaluator_roots() const { return processors * kBlockSize; }
};

inline Status device_fill(DeviceFill& fill) {
  int device = 0, processors = 0, threads = 0;
  if (auto status = check(cudaGetDevice(&device), "cudaGetDevice"); !status) return status;
  if (auto status = check(
          cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device),
          "cudaDeviceGetAttribute");
      !status) return status;
  if (auto status = check(
          cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device),
          "cudaDeviceGetAttribute");
      !status) return status;
  fill.processors = static_cast<std::uint32_t>(std::max(1, processors));
  fill.resident_threads = fill.processors * static_cast<std::uint32_t>(std::max(1, threads));
  return {};
}

// Whether rewrite enumerates cuts layer by layer (dependent cuts, each merged from the cuts of
// its fanins) or searches every root independently. Dependent cuts are the richer set but run
// one serial step per level, and each step can only use the nodes of its own level. Levels
// narrower than a warp (kCutWarpWidth) are fused into one single-block launch per run, still
// one serial step per level. Two measures of that serial cost, both against `fill` = the nodes
// that put a block on every multiprocessor:
//  - Launches: a wide level or a run of narrow levels is one launch. A launch that holds less
//    than `fill` nodes on average spends most of its time dispatching. A fused run steps through
//    its levels one by one inside one block, but every level holds at least one AND, so the
//    serial length of a run is bounded by the AND count and its cost by the work itself.
//  - Padding: a narrow level still occupies the device for a step, so it counts as `fill`
//    nodes of time. Without zero gain, the padded work may exceed the real work by at most a
//    quarter. Zero-gain rounds keep the dependent cuts whatever the padding.
// Both measures are ratios of work to device fill, so the choice scales with the device.
inline bool use_layered_cuts(std::span<const std::uint32_t> offsets, bool allow_zero_gain,
                             std::uint32_t fill) {
  if (offsets.size() < 2) return true;
  std::uint64_t launches = 0, padded = 0;
  bool in_narrow_run = false;
  for (std::size_t i = 1; i < offsets.size(); ++i) {
    const std::uint64_t width = offsets[i] - offsets[i - 1];
    const bool narrow = width < kCutWarpWidth;
    launches += !(narrow && in_narrow_run);
    in_narrow_run = narrow;
    padded += narrow ? fill : width;
  }
  const std::uint64_t ands = offsets.back() - offsets.front();
  return ands >= launches * fill && (allow_zero_gain || 5 * ands >= 4 * padded);
}

// The most threads a root kernel with per-thread scratch launches. Zero in cap asks the device.
inline Status scratch_thread_cap(std::uint32_t& cap) {
  if (cap) return {};
  int device = 0, processors = 0;
  if (auto status = check(cudaGetDevice(&device), "cudaGetDevice"); !status) return status;
  if (auto status = check(
          cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device),
          "cudaDeviceGetAttribute");
      !status) return status;
  cap = static_cast<std::uint32_t>(processors) * kScratchBlocksPerProcessor * kBlockSize;
  return {};
}

__host__ __device__ constexpr std::uint32_t blocks(std::uint32_t count) {
  return count / kBlockSize + (count % kBlockSize != 0);
}

#ifdef __CUDACC__
// Combine edges with the same destination in the active lanes. A warp
// may arrive in several groups; each group contributes its own edge count.
__device__ inline void count_fanin_use(std::uint32_t* counts, NodeId id) {
  const unsigned peers = __match_any_sync(__activemask(), id);
  if ((threadIdx.x & 31u) == __ffs(peers) - 1) atomicAdd(counts + id, __popc(peers));
}

__device__ inline std::uint32_t thread_index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}
#endif

}  // namespace aig::gpu::detail
