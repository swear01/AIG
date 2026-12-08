#pragma once

#include <span>

#include <cuda_runtime.h>

#include "gpu/analysis.hpp"

namespace aig::gpu::detail {

inline Status check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return {};
  return std::unexpected(std::string(operation) + ": " + cudaGetErrorString(status));
}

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
inline constexpr std::uint32_t kMaxNarrowLevels = 256;

inline bool use_layered_cuts(std::span<const std::uint32_t> offsets, bool allow_zero_gain) {
  constexpr std::uint32_t kMaxCutBatches = 1024;
  std::uint32_t batches = 0;
  std::uint32_t narrow_run = 0;
  for (std::size_t i = 1; i < offsets.size(); ++i) {
    const auto width = offsets[i] - offsets[i - 1];
    if (width >= kCutWarpWidth) {
      ++batches;
      narrow_run = 0;
    } else {
      batches += narrow_run == 0;
      ++narrow_run;
      // In zero-gain mode, keep the dependent cuts and charge each fused launch.
      if (narrow_run == kMaxNarrowLevels) {
        if (!allow_zero_gain) return false;
        narrow_run = 0;
      }
    }
    if (batches >= kMaxCutBatches) return false;
  }
  // Batches with little independent work spend most of their time dispatching.
  constexpr auto kMinCutsPerBatch = 4 * kBlockSize;
  return offsets.empty() || offsets.back() >= std::uint64_t{batches} * kMinCutsPerBatch;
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
__device__ inline std::uint32_t thread_index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}
#endif

}  // namespace aig::gpu::detail
