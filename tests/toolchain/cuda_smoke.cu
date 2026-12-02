// Minimal host/device check: one function compiled for both sides must agree,
// and host code built through nvcc can use C++23 library features.
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <expected>
#include <print>
#include <vector>

namespace aig {

__host__ __device__ inline std::uint32_t mix(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  return x;
}

__global__ void mix_kernel(const std::uint32_t* in, std::uint32_t* out, std::uint32_t n) {
  std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = mix(in[i]);
}

std::expected<void, const char*> check(cudaError_t e) {
  if (e != cudaSuccess) return std::unexpected(cudaGetErrorString(e));
  return {};
}

}  // namespace aig

int main() {
  constexpr std::uint32_t n = 1024 + 37;  // not a multiple of the block size
  std::vector<std::uint32_t> in(n), out(n);
  for (std::uint32_t i = 0; i < n; ++i) in[i] = i * 2654435761U;
  std::uint32_t *d_in = nullptr, *d_out = nullptr;
  auto ok = aig::check(cudaMalloc(&d_in, n * sizeof(std::uint32_t)))
                .and_then([&] { return aig::check(cudaMalloc(&d_out, n * sizeof(std::uint32_t))); })
                .and_then([&] {
                  return aig::check(cudaMemcpy(d_in, in.data(), n * sizeof(std::uint32_t),
                                               cudaMemcpyHostToDevice));
                })
                .and_then([&] {
                  aig::mix_kernel<<<(n + 255) / 256, 256>>>(d_in, d_out, n);
                  return aig::check(cudaGetLastError());
                })
                .and_then([&] {
                  return aig::check(cudaMemcpy(out.data(), d_out, n * sizeof(std::uint32_t),
                                               cudaMemcpyDeviceToHost));
                });
  auto freed_in = aig::check(cudaFree(d_in));
  auto freed_out = aig::check(cudaFree(d_out));
  if (ok) ok = freed_in.and_then([&] { return freed_out; });
  if (!ok) {
    std::println(stderr, "CUDA error: {}", ok.error());
    return 1;
  }
  for (std::uint32_t i = 0; i < n; ++i) {
    if (out[i] != aig::mix(in[i])) {
      std::println(stderr, "mismatch at {}", i);
      return 1;
    }
  }
  std::println("cuda ok");
  return 0;
}
