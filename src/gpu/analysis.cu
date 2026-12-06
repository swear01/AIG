#include "internal.cuh"
#include "tiles.cuh"

#include <algorithm>
#include <atomic>
#include <limits>
#include <numeric>
#include <utility>

#include <cub/device/device_scan.cuh>

namespace aig::gpu {

detail::WordBuffer::~WordBuffer() {
  if (stream_ordered_) cudaDeviceSynchronize();
  if (data_) cudaFree(data_);
  if (pool_) cudaMemPoolDestroy(pool_);
}

Status detail::WordBuffer::reserve(std::size_t words) {
  if (words <= capacity_) return {};
  std::uint32_t* next = nullptr;
  if (auto status = check(cudaMalloc(&next, words * sizeof(*next)), "cudaMalloc");
      !status) return status;
  if (stream_ordered_) {
    if (auto status = check(cudaDeviceSynchronize(), "retire GPU scratch"); !status) {
      cudaFree(next);
      return status;
    }
  }
  if (data_) {
    if (auto status = check(cudaFree(data_), "cudaFree"); !status) {
      cudaFree(next);
      return status;
    }
  }
  data_ = next;
  capacity_ = words;
  stream_ordered_ = false;
  return {};
}

Status detail::WordBuffer::reserve_released(std::size_t words, cudaStream_t stream) {
  if (words <= capacity_) return {};
  const bool retire_pool_allocation = stream_ordered_;
  if (auto status = discard(stream); !status) return status;
  if (retire_pool_allocation) {
    if (auto status = check(cudaStreamSynchronize(stream), "retire released GPU buffer"); !status)
      return status;
  }
  std::uint32_t* next = nullptr;
  if (auto status = check(cudaMalloc(&next, words * sizeof(*next)), "cudaMalloc"); !status)
    return status;
  data_ = next;
  capacity_ = words;
  stream_ordered_ = false;
  return {};
}

Status detail::WordBuffer::reserve_scratch(std::size_t words, cudaStream_t stream) {
  if (words <= capacity_) return {};
  const bool retire_pool_allocation = stream_ordered_;
  if (auto status = discard(stream); !status) return status;
  constexpr std::uint64_t max_pool_bytes = 8ull << 30;
  const auto bytes = words * sizeof(*data_);
  // The pool releases retired pages at synchronization. Avoid reserving a
  // second backing region while the preceding allocation is still pending free.
  if (retire_pool_allocation || bytes > max_pool_bytes) {
    if (auto status = check(cudaStreamSynchronize(stream), "retire GPU scratch"); !status)
      return status;
  }
  if (bytes > max_pool_bytes) return reserve(words);
  if (!pool_) {
    cudaMemPoolProps props{};
    props.allocType = cudaMemAllocationTypePinned;
    props.location.type = cudaMemLocationTypeDevice;
    if (auto status = check(cudaGetDevice(&props.location.id), "get GPU scratch device"); !status)
      return status;
    // The default CUDA pool can reserve more address space than a process is allowed.
    props.maxSize = max_pool_bytes;
    const auto rc = cudaMemPoolCreate(&pool_, &props);
    if (rc == cudaErrorNotSupported || rc == cudaErrorMemoryAllocation) {
      cudaGetLastError();
      return reserve(words);
    }
    if (auto status = check(rc, "create GPU scratch pool"); !status) return status;
  }
  const auto rc = cudaMallocFromPoolAsync(&data_, bytes, pool_, stream);
  if (auto status = check(rc, "allocate GPU scratch from pool"); !status) {
    data_ = nullptr;
    if (rc != cudaErrorMemoryAllocation) return status;
    cudaGetLastError();
    if (auto sync = check(cudaStreamSynchronize(stream), "retire GPU scratch"); !sync)
      return sync;
    return reserve(words);
  }
  capacity_ = words;
  stream_ordered_ = true;
  return {};
}

Status detail::WordBuffer::discard(cudaStream_t stream) {
  if (!data_) return {};
  const auto status = stream_ordered_ ? check(cudaFreeAsync(data_, stream), "cudaFreeAsync")
                                     : check(cudaFree(data_), "cudaFree");
  if (!status) return status;
  data_ = nullptr;
  capacity_ = 0;
  stream_ordered_ = false;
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

__global__ void init_resident_analysis(AigView g, std::uint32_t* data) {
  const auto node = detail::thread_index();
  const std::size_t n = g.node_count;
  if (node >= n) return;
  data[node] = 0;
  data[n + node] = node < g.first_and ? 0u : kLitInvalid;
  data[2 * n + node] = 1;
  if (node == 0) {
    data[3 * n] = 0;  // depth
    data[3 * n + 1] = 0;  // forward tile counter
    data[3 * n + 2] = 0;  // reverse tile counter
  }
}

__global__ void count_and_uses(AigView g, std::uint32_t* fanout) {
  const auto node = detail::thread_index() + g.first_and;
  if (node >= g.node_count) return;
  atomicAdd(fanout + (g.fanin0[node] >> 1), 1u);
  atomicAdd(fanout + (g.fanin1[node] >> 1), 1u);
}

struct ForwardLevel {
  AigView g;
  std::uint32_t* levels;

  __device__ bool operator()(NodeId node) const {
    const auto left = detail::DeviceAtomic(levels[g.fanin0[node] >> 1])
                          .load(cuda::memory_order_relaxed);
    const auto right = detail::DeviceAtomic(levels[g.fanin1[node] >> 1])
                           .load(cuda::memory_order_relaxed);
    if (left == kLitInvalid || right == kLitInvalid) return false;
    detail::DeviceAtomic(levels[node]).store(1 + max(left, right), cuda::memory_order_relaxed);
    return true;
  }
};

struct ReverseLevel {
  AigView g;
  std::uint32_t* levels;
  std::uint32_t* pending;

  __device__ bool operator()(NodeId node) const {
    if (detail::DeviceAtomic(pending[node]).load(cuda::memory_order_acquire) != 0) return false;
    const auto level = levels[node] + 1;
    const NodeId left = g.fanin0[node] >> 1, right = g.fanin1[node] >> 1;
    atomicMax(levels + left, level);
    atomicMax(levels + right, level);
    detail::DeviceAtomic(pending[left]).fetch_sub(1u, cuda::memory_order_release);
    detail::DeviceAtomic(pending[right]).fetch_sub(1u, cuda::memory_order_release);
    return true;
  }
};

__global__ void forward_levels(AigView g, std::uint32_t* level, std::uint32_t* next_tile) {
  detail::tile_traverse<false>(g.node_count, g.first_and, next_tile, ForwardLevel{g, level});
}

__global__ void reverse_levels(AigView g, std::uint32_t* level, std::uint32_t* pending,
                               std::uint32_t* next_tile) {
  detail::tile_traverse<true>(g.node_count, g.first_and, next_tile,
                             ReverseLevel{g, level, pending});
}

__global__ void count_levels(AigView g, const std::uint32_t* level, std::uint32_t max_level,
                              std::uint32_t* offsets) {
  const auto node = detail::thread_index() + g.first_and;
  if (node >= g.node_count) return;
  const auto l = level[node];
  if (l && l <= max_level) atomicAdd(offsets + l, 1u);
}

__global__ void place_nodes(AigView g, const std::uint32_t* level, std::uint32_t max_level,
                             const std::uint32_t* offsets, std::uint32_t* next, NodeId* nodes) {
  const auto node = detail::thread_index() + g.first_and;
  if (node >= g.node_count) return;
  const auto l = level[node];
  if (l && l <= max_level) nodes[offsets[l - 1] + atomicAdd(next + l, 1u)] = node;
}

}  // namespace

void DeviceAig::set_resident(AigView view, std::uint32_t depth) {
  view_ = view;
  depth_ = depth;
  and_by_level_ = nullptr;
  device_level_begin_ = nullptr;
  level_begin_.clear();
  revision_ = next_revision.fetch_add(1, std::memory_order_relaxed);
}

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

Status upload_resident(const Aig& g, DeviceAig& out, cudaStream_t stream) {
  if (auto valid = check_topological(g); !valid) return std::unexpected(valid.error().message);
  if (g.pos.size() > std::numeric_limits<std::uint32_t>::max()) {
    return std::unexpected("too many primary outputs for GPU analysis");
  }
  const std::size_t n = g.num_nodes();
  const auto graph_depth = aig::depth(g);
  out.view_ = {};
  out.depth_ = 0;
  if (auto status = out.storage_.reserve(2 * n + g.pos.size()); !status) return status;
  auto* data = out.storage_.data();
  const auto copy = [stream](Lit* dst, const std::vector<Lit>& src) -> Status {
    if (src.empty()) return {};
    auto status = detail::check(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(Lit),
                                                cudaMemcpyHostToDevice, stream),
                                "upload GPU AIG");
    if (!status) cudaStreamSynchronize(stream);
    return status;
  };
  if (auto status = copy(data, g.fanin0); !status) return status;
  if (auto status = copy(data + n, g.fanin1); !status) return status;
  if (auto status = copy(data + 2 * n, g.pos); !status) return status;
  if (auto status = detail::check(cudaStreamSynchronize(stream), "upload GPU AIG"); !status)
    return status;
  out.set_resident({data, data + n, data + 2 * n, g.num_nodes(), g.first_and(), g.num_pos()},
                   graph_depth);
  return {};
}

Status analyze(const DeviceAig& g, DeviceAnalysis& out, cudaStream_t stream) {
  const auto graph = g.view();
  const std::size_t n = graph.node_count;
  if (!n || g.level_begin_.empty()) return std::unexpected("GPU graph has no uploaded schedule");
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

Status analyze_resident(const DeviceAig& g, DeviceAnalysis& out, cudaStream_t stream) {
  const auto graph = g.view();
  const std::size_t n = graph.node_count;
  if (!n) return std::unexpected("GPU graph is unavailable");
  out.view_ = {};
  if (detail::narrow_deep(graph, g.depth())) {
    // Narrow critical paths move faster through a linear host sweep than through
    // the cross-block fanout dependencies of the resident kernels.
    auto& host = out.host_graph_;
    if (out.host_revision_ != g.revision_) {
      out.host_revision_ = 0;
      host.num_pis = graph.first_and - 1;
      host.fanin0.resize(n);
      host.fanin1.resize(n);
      host.pos.resize(graph.po_count);
      const auto copy = [&](std::vector<Lit>& dst, const Lit* src) {
        if (dst.empty()) return Status{};
        auto status = detail::check(cudaMemcpyAsync(dst.data(), src, dst.size() * sizeof(Lit),
                                                    cudaMemcpyDeviceToHost, stream),
                                    "download graph for analysis");
        if (!status) cudaStreamSynchronize(stream);
        return status;
      };
      if (auto status = copy(host.fanin0, graph.fanin0); !status) return status;
      if (auto status = copy(host.fanin1, graph.fanin1); !status) return status;
      if (auto status = copy(host.pos, graph.pos); !status) return status;
      if (auto status = detail::check(cudaStreamSynchronize(stream), "download graph for analysis");
          !status) return status;
      out.host_revision_ = g.revision_;
    }
    aig::analyze(host, out.host_analysis_);
    return upload_analysis(g, out.host_analysis_, out, stream);
  }
  if (auto status = out.storage_.reserve(4 * n + 3); !status) return status;
  auto* data = out.storage_.data();
  using detail::blocks;
  using detail::kBlockSize;
  init_resident_analysis<<<blocks(graph.node_count), kBlockSize, 0, stream>>>(graph, data);
  if (auto status = detail::check(cudaGetLastError(), "init_resident_analysis"); !status)
    return status;
  if (const auto ands = graph.node_count - graph.first_and; ands) {
    count_and_uses<<<blocks(ands), kBlockSize, 0, stream>>>(graph, data);
    if (auto status = detail::check(cudaGetLastError(), "count_and_uses"); !status) return status;
    auto* pending = data + 3 * n + 3;
    if (auto status = detail::check(cudaMemcpyAsync(pending, data, n * sizeof(*data),
                                    cudaMemcpyDeviceToDevice, stream), "copy GPU AND uses");
        !status) return status;
    const auto tiles = detail::tile_blocks(ands);
    forward_levels<<<tiles, kBlockSize, 0, stream>>>(graph, data + n, data + 3 * n + 1);
    if (auto status = detail::check(cudaGetLastError(), "forward_levels"); !status) return status;
    reverse_levels<<<detail::scaled_tile_blocks(ands), kBlockSize, 0, stream>>>(
        graph, data + 2 * n, pending, data + 3 * n + 2);
    if (auto status = detail::check(cudaGetLastError(), "reverse_levels"); !status) return status;
  }
  if (graph.po_count) {
    count_outputs<<<blocks(graph.po_count), kBlockSize, 0, stream>>>(graph, data);
    if (auto status = detail::check(cudaGetLastError(), "count_outputs"); !status) return status;
  }
  out.view_ = {data, data + n, data + 2 * n, data + 3 * n, graph.node_count};
  out.revision_ = g.revision_;
  return {};
}

Status prepare_schedule(DeviceAig& g, const DeviceAnalysis& a, cudaStream_t stream) {
  const auto graph = g.view();
  if (!graph.node_count || !a.view().node_count || a.revision_ != g.revision_) {
    return std::unexpected("GPU schedule requires analysis of the current graph");
  }
  if (!g.level_begin_.empty()) return {};
  const auto ands = graph.node_count - graph.first_and;
  if (ands == 0) {
    g.level_begin_.assign(1, 0);
    return {};
  }
  const std::size_t levels = std::size_t{g.depth()} + 1;
  if (auto status = g.schedule_.reserve(ands + 2 * levels); !status) return status;
  auto* nodes = g.schedule_.data();
  auto* offsets = nodes + ands;
  auto* next = offsets + levels;
  std::size_t temp_bytes = 0;
  const auto scan = [&](void* temp) {
    return detail::check(cub::DeviceScan::InclusiveSum(temp, temp_bytes, offsets, offsets,
                                                      levels, stream),
                         "prefix scan GPU level counts");
  };
  if (auto status = scan(nullptr); !status) return status;
  if (auto status = g.schedule_scan_.reserve((temp_bytes + 3) / 4); !status) return status;
  if (auto status = detail::check(cudaMemsetAsync(offsets, 0, 2 * levels * sizeof(*offsets),
                                                 stream), "initialize GPU level counts");
      !status) return status;
  using detail::blocks;
  using detail::kBlockSize;
  count_levels<<<blocks(ands), kBlockSize, 0, stream>>>(graph, a.view().level, g.depth(), offsets);
  if (auto status = detail::check(cudaGetLastError(), "count_levels"); !status) return status;
  if (auto status = scan(g.schedule_scan_.data()); !status) return status;
  place_nodes<<<blocks(ands), kBlockSize, 0, stream>>>(graph, a.view().level, g.depth(),
                                                     offsets, next, nodes);
  if (auto status = detail::check(cudaGetLastError(), "place_nodes"); !status) return status;
  g.level_begin_.resize(levels);
  if (auto status = detail::copy_and_wait(g.level_begin_.data(), offsets, levels * sizeof(*offsets),
                                          cudaMemcpyDeviceToHost, stream);
      !status) {
    g.level_begin_.clear();
    return status;
  }
  if (g.level_begin_.back() != ands) {
    g.level_begin_.clear();
    return std::unexpected("GPU schedule found an AND beyond the graph depth");
  }
  g.and_by_level_ = nodes;
  g.device_level_begin_ = offsets;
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
