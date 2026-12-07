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
// Above this size, the candidate-count readback avoids gigabytes of unused slots.
inline constexpr std::uint32_t kSparseCandidateAnds = 1u << 23;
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

__host__ __device__ constexpr std::uint32_t blocks(std::uint32_t count) {
  return count / kBlockSize + (count % kBlockSize != 0);
}

#ifdef __CUDACC__
__device__ inline std::uint32_t thread_index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}
#endif

}  // namespace aig::gpu::detail
