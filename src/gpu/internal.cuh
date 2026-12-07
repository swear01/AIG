#pragma once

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
// Same size today as the sparse-candidate cutoff, but a separate knob.
inline constexpr std::uint32_t kAlapMinAnds = kSparseCandidateAnds;
inline constexpr std::uint32_t kMaxNarrowLevels = 256;

inline constexpr std::uint32_t kVeryNarrowWidth = 8;

inline bool narrow_deep(AigView graph, std::uint32_t depth, std::uint32_t max_width = 64) {
  return depth >= 1024 && (graph.node_count - graph.first_and) / depth < max_width;
}

__host__ __device__ constexpr std::uint32_t blocks(std::uint32_t count) {
  return count / kBlockSize + (count % kBlockSize != 0);
}

__device__ inline std::uint32_t thread_index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

}  // namespace aig::gpu::detail
