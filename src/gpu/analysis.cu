#include "internal.cuh"

#include <algorithm>
#include <atomic>
#include <limits>
#include <numeric>
#include <utility>

namespace aig::gpu {

detail::WordBuffer::~WordBuffer() {
  if (data_) cudaFree(data_);
}

Status detail::WordBuffer::reserve(std::size_t words) {
  if (words <= capacity_) return {};
  std::uint32_t* next = nullptr;
  if (auto status = check(cudaMalloc(&next, words * sizeof(*next)), "cudaMalloc");
      !status) return status;
  if (data_) {
    if (auto status = check(cudaFree(data_), "cudaFree"); !status) {
      cudaFree(next);
      return status;
    }
  }
  data_ = next;
  capacity_ = words;
  return {};
}

namespace {
// A new DeviceAig in the same storage must get a different snapshot stamp.
std::atomic<std::uint64_t> next_revision{1};

__global__ void init_analysis(std::uint32_t* data, std::uint32_t n) {
  const auto i = detail::thread_index();
  if (i >= n) return;
  data[i] = 0;
  data[std::size_t{n} + i] = 0;
  data[std::size_t{2} * n + i] = 1;
  if (i == 0) data[std::size_t{3} * n] = 0;
}

__device__ void analyze_nodes(AigView g, std::uint32_t* data, std::uint32_t i,
                               const NodeId* forward, std::uint32_t forward_count,
                               const NodeId* reverse, std::uint32_t reverse_count) {
  if (i < forward_count) {
    auto* level = data + g.node_count;
    const NodeId node = forward[i];
    level[node] = 1 + max(level[g.fanin0[node] >> 1], level[g.fanin1[node] >> 1]);
  }
  if (i < reverse_count) {
    auto* rev = data + std::size_t{2} * g.node_count;
    const NodeId node = reverse[i];
    const NodeId left = g.fanin0[node] >> 1;
    const NodeId right = g.fanin1[node] >> 1;
    const auto parent_rev = rev[node] + 1;
    atomicMax(&rev[left], parent_rev);
    atomicMax(&rev[right], parent_rev);
    atomicAdd(&data[left], 1u);
    atomicAdd(&data[right], 1u);
  }
}

__global__ void analyze_level(AigView g, std::uint32_t* data,
                              const NodeId* forward, std::uint32_t forward_count,
                              const NodeId* reverse, std::uint32_t reverse_count) {
  analyze_nodes(g, data, detail::thread_index(), forward, forward_count, reverse, reverse_count);
}

__global__ void analyze_narrow(AigView g, std::uint32_t* data, const NodeId* nodes,
                               const std::uint32_t* begin, std::uint32_t lo,
                               std::uint32_t hi, std::uint32_t steps) {
  for (std::uint32_t i = 0; i < steps; ++i, ++lo, --hi) {
    analyze_nodes(g, data, threadIdx.x, nodes + begin[lo], begin[lo + 1] - begin[lo],
                  nodes + begin[hi - 1], begin[hi] - begin[hi - 1]);
    __syncthreads();
  }
}

__global__ void count_outputs(AigView g, std::uint32_t* data) {
  const auto i = detail::thread_index();
  if (i >= g.po_count) return;
  const NodeId node = g.pos[i] >> 1;
  atomicAdd(&data[node], 1u);
  atomicMax(data + std::size_t{3} * g.node_count, data[std::size_t{g.node_count} + node]);
}

}  // namespace

Status upload(const Aig& g, DeviceAig& out, cudaStream_t stream) {
  if (auto valid = check_topological(g); !valid) return std::unexpected(valid.error().message);
  if (g.pos.size() > std::numeric_limits<std::uint32_t>::max()) {
    return std::unexpected("too many primary outputs for GPU analysis");
  }

  const auto levels = compute_levels(g);
  const auto max_level = *std::ranges::max_element(levels);
  std::vector<std::uint32_t> begin(std::size_t{max_level} + 1, 0);
  for (NodeId node = g.first_and(); node < g.num_nodes(); ++node) ++begin[levels[node]];
  std::partial_sum(begin.begin(), begin.end(), begin.begin());
  auto next = begin;

  const std::size_t n = g.num_nodes();
  const std::size_t schedule = 2 * n + g.pos.size();
  const auto offsets = schedule + g.num_ands();
  const auto words = offsets + begin.size();
  std::vector<std::uint32_t> upload_data(words);
  std::ranges::copy(g.fanin0, upload_data.data());
  std::ranges::copy(g.fanin1, upload_data.data() + n);
  std::ranges::copy(g.pos, upload_data.data() + 2 * n);
  // Decrement end offsets in reverse ID order to preserve contiguous accesses.
  for (NodeId node = g.num_nodes(); node-- > g.first_and();) {
    upload_data[schedule + --next[levels[node]]] = node;
  }
  std::ranges::copy(begin, upload_data.data() + offsets);

  out.depth_ = 0;
  out.view_ = {};
  out.revision_ = next_revision.fetch_add(1, std::memory_order_relaxed);
  if (auto status = out.storage_.reserve(words); !status) return status;
  auto* data = out.storage_.data();
  if (auto status = detail::copy_and_wait(data, upload_data.data(),
          words * sizeof(*data), cudaMemcpyHostToDevice, stream); !status) return status;
  out.view_ = {data, data + n, data + 2 * n, g.num_nodes(), g.first_and(), g.num_pos()};
  out.and_by_level_ = data + schedule;
  out.device_level_begin_ = data + offsets;
  out.level_begin_ = std::move(begin);
  for (const Lit po : g.pos) out.depth_ = std::max(out.depth_, levels[lit_id(po)]);
  return {};
}

Status analyze(const DeviceAig& g, DeviceAnalysis& out, cudaStream_t stream) {
  const auto graph = g.view();
  const std::size_t n = graph.node_count;
  if (!n) return std::unexpected("GPU graph has not been uploaded");
  out.view_ = {};
  if (auto status = out.storage_.reserve(3 * n + 1); !status) return status;
  auto* data = out.storage_.data();
  using detail::blocks;
  using detail::kBlockSize;
  init_analysis<<<blocks(graph.node_count), kBlockSize, 0, stream>>>(data, graph.node_count);
  if (auto status = detail::check(cudaGetLastError(), "init_analysis"); !status) return status;

  // Forward and reverse traversals have independent dependencies and share a launch.
  const auto& begin = g.level_begin_;
  for (std::uint32_t lo = 0, hi = begin.size() - 1; hi != 0;) {
    const auto forward_count = begin[lo + 1] - begin[lo];
    const auto reverse_count = begin[hi] - begin[hi - 1];
    const auto width = std::max(forward_count, reverse_count);
    std::uint32_t steps = 1;
    if (width <= kBlockSize) {
      while (steps < hi && steps < detail::kMaxNarrowLevels &&
             begin[lo + steps + 1] - begin[lo + steps] <= kBlockSize &&
             begin[hi - steps] - begin[hi - steps - 1] <= kBlockSize) ++steps;
    }
    if (steps == 1) {
      analyze_level<<<blocks(width), kBlockSize, 0, stream>>>(
          graph, data, g.and_by_level_ + begin[lo], forward_count,
          g.and_by_level_ + begin[hi - 1], reverse_count);
    } else {
      analyze_narrow<<<1, kBlockSize, 0, stream>>>(
          graph, data, g.and_by_level_, g.device_level_begin_, lo, hi, steps);
    }
    if (auto status = detail::check(cudaGetLastError(), "analyze_level"); !status) return status;
    lo += steps;
    hi -= steps;
  }
  if (graph.po_count) {
    count_outputs<<<blocks(graph.po_count), kBlockSize, 0, stream>>>(graph, data);
    if (auto status = detail::check(cudaGetLastError(), "count_outputs"); !status) return status;
  }
  out.view_ = {data, data + n, data + 2 * n, data + 3 * n, graph.node_count};
  out.revision_ = g.revision_;
  return {};
}

Status upload_analysis(const DeviceAig& g, const Analysis& analysis, DeviceAnalysis& out,
                       cudaStream_t stream) {
  const auto n = std::size_t{g.view().node_count};
  if (!n || analysis.fanout.size() != n || analysis.level.size() != n ||
      analysis.rev_level.size() != n || analysis.depth != g.depth()) {
    return std::unexpected("host analysis does not match the uploaded graph");
  }
  out.view_ = {};
  if (auto status = out.storage_.reserve(3 * n + 1); !status) return status;
  auto* data = out.storage_.data();
  const auto copy = [&](std::uint32_t* dst, std::span<const std::uint32_t> src) {
    auto status = detail::check(cudaMemcpyAsync(dst, src.data(), src.size_bytes(),
                                                cudaMemcpyHostToDevice, stream),
                                "upload host analysis");
    if (!status) cudaStreamSynchronize(stream);
    return status;
  };
  if (auto status = copy(data, analysis.fanout); !status) return status;
  if (auto status = copy(data + n, analysis.level); !status) return status;
  if (auto status = copy(data + 2 * n, analysis.rev_level); !status) return status;
  if (auto status = copy(data + 3 * n, std::span{&analysis.depth, 1}); !status) return status;
  if (auto status = detail::check(cudaStreamSynchronize(stream), "upload host analysis"); !status)
    return status;
  out.view_ = {data, data + n, data + 2 * n, data + 3 * n, g.view().node_count};
  out.revision_ = g.revision_;
  return {};
}

Status download(const DeviceAnalysis& a, Analysis& out, cudaStream_t stream) {
  const auto view = a.view();
  const std::size_t n = view.node_count;
  if (!n) return std::unexpected("GPU analysis is unavailable");
  std::vector<std::uint32_t> data(3 * n + 1);
  if (auto status = detail::copy_and_wait(data.data(), view.fanout,
          data.size() * sizeof(data[0]), cudaMemcpyDeviceToHost, stream); !status) return status;
  out.fanout.assign(data.data(), data.data() + n);
  out.level.assign(data.data() + n, data.data() + 2 * n);
  out.rev_level.assign(data.data() + 2 * n, data.data() + 3 * n);
  out.depth = data.back();
  return {};
}

}  // namespace aig::gpu
