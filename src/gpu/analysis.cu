#include "input.cuh"
#include "internal.cuh"
#include "rank_levels.cuh"
#include "tiles.cuh"

#include <algorithm>
#include <atomic>
#include <limits>
#include <numeric>
#include <utility>

#include <cub/device/device_scan.cuh>

namespace aig::gpu {

namespace {
// Set by the first allocation, so an idle process that never used CUDA does not start it.
std::atomic<bool> pool_used{false};

cudaError_t default_pool(cudaMemPool_t& pool) {
  int device = 0;
  if (const auto status = cudaGetDevice(&device); status != cudaSuccess) return status;
  return cudaDeviceGetDefaultMemPool(&pool, device);
}
}  // namespace

cudaError_t detail::trim_pool() {
  if (!pool_used.load(std::memory_order_relaxed)) return cudaSuccess;
  cudaMemPool_t pool{};
  if (const auto status = default_pool(pool); status != cudaSuccess) return status;
  // Only blocks whose release has completed can go back to the driver.
  if (const auto status = cudaDeviceSynchronize(); status != cudaSuccess) return status;
  return cudaMemPoolTrimTo(pool, 0);
}

namespace {
// Buffers come from the device's default stream-ordered pool. By default it hands freed
// memory back to the driver at the next synchronization, and a pass on a large graph then
// maps the same gigabytes again several times. The pool keeps them instead, until
// trim_pool() returns what no buffer uses.
Status allocate_words(std::uint32_t*& data, std::size_t words) {
  cudaMemPool_t pool{};
  if (auto status = detail::check(default_pool(pool), "GPU memory pool"); !status) return status;
  auto threshold = std::numeric_limits<std::uint64_t>::max();
  if (auto status = detail::check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold,
                                                          &threshold), "GPU memory pool"); !status)
    return status;
  pool_used.store(true, std::memory_order_relaxed);
  auto result = cudaMallocAsync(&data, words * sizeof(*data), nullptr);
  if (result == cudaErrorMemoryAllocation) {
    // Blocks kept for reuse may not fit this request. Return them and ask once more.
    cudaGetLastError();
    if (detail::trim_pool() == cudaSuccess)
      result = cudaMallocAsync(&data, words * sizeof(*data), nullptr);
  }
  if (auto status = detail::check(result, "cudaMalloc"); !status) return status;
  // Callers use the buffer on their own (often non-blocking) streams, which are not ordered
  // after the legacy default stream, so wait for the allocation before handing it out.
  if (auto status = detail::check(cudaStreamSynchronize(nullptr), "cudaMalloc"); !status) {
    cudaFreeAsync(data, nullptr);
    return status;
  }
  return {};
}
}  // namespace

// Queued kernels on any stream can still read the buffer, so every release waits for
// the whole device before freeing.
detail::WordBuffer::~WordBuffer() {
  if (!data_) return;
  cudaDeviceSynchronize();
  cudaFreeAsync(data_, nullptr);
}

Status detail::WordBuffer::reserve(std::size_t words) {
  if (words <= capacity_) return {};
  std::uint32_t* next = nullptr;
  if (auto status = allocate_words(next, words); !status) return status;
  if (data_) {
    if (auto status = check(cudaDeviceSynchronize(), "retire GPU buffer"); !status) {
      cudaFreeAsync(next, nullptr);
      return status;
    }
    if (auto status = check(cudaFreeAsync(data_, nullptr), "cudaFree"); !status) {
      cudaFreeAsync(next, nullptr);
      return status;
    }
  }
  data_ = next;
  capacity_ = words;
  return {};
}

Status detail::WordBuffer::reserve_released(std::size_t words) {
  if (words <= capacity_) return {};
  if (auto status = discard(); !status) return status;
  std::uint32_t* next = nullptr;
  if (auto status = allocate_words(next, words); !status) return status;
  data_ = next;
  capacity_ = words;
  return {};
}

Status detail::WordBuffer::discard() {
  if (!data_) return {};
  if (auto status = check(cudaDeviceSynchronize(), "retire GPU buffer"); !status) return status;
  if (auto status = check(cudaFreeAsync(data_, nullptr), "cudaFree"); !status) return status;
  data_ = nullptr;
  capacity_ = 0;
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
  const unsigned lanes = __activemask();
  const auto high = __reduce_max_sync(lanes, data[std::size_t{g.node_count} + node]);
  if ((threadIdx.x & 31u) == __ffs(lanes) - 1) atomicMax(data + std::size_t{3} * g.node_count, high);
}

__global__ void init_resident_analysis(AigView g, std::uint32_t* data,
                                       const std::uint32_t* and_uses) {
  const auto node = detail::thread_index();
  const std::size_t n = g.node_count;
  if (node >= n) return;
  const auto uses = and_uses ? and_uses[node] : 0;
  data[node] = uses;
  if (and_uses) data[3 * n + 3 + node] = uses;  // pending for the reverse walk
  data[n + node] = node < g.first_and ? 0u : kLitInvalid;
  data[2 * n + node] = 1;
  if (node == 0) {
    data[3 * n] = 0;  // depth
    data[3 * n + 1] = 0;  // forward tile counter
    data[3 * n + 2] = 0;  // reverse tile counter
    data[4 * n + 3] = 0;  // set when the tile walk stalls
  }
}

__global__ void count_and_uses(AigView g, std::uint32_t* fanout) {
  const auto node = detail::thread_index() + g.first_and;
  if (node >= g.node_count) return;
  detail::count_fanin_use(fanout, g.fanin0[node] >> 1);
  detail::count_fanin_use(fanout, g.fanin1[node] >> 1);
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

template <bool GroupInputs>
struct ReverseLevel {
  AigView g;
  std::uint32_t* levels;
  std::uint32_t* pending;

  __device__ bool operator()(NodeId node) const {
    if (detail::DeviceAtomic(pending[node]).load(cuda::memory_order_acquire) != 0) return false;
    const auto level = levels[node] + 1;
    const NodeId left = g.fanin0[node] >> 1, right = g.fanin1[node] >> 1;
    const auto send = [&](NodeId id) {
      if (!GroupInputs || id >= g.first_and) {
        atomicMax(levels + id, level);
        return;
      }
      // All AND uses of an input contribute to its reverse level, but
      // the walk never waits for it. Reduce equal destinations in a warp.
      const unsigned peers = __match_any_sync(__activemask(), id);
      const auto high = __reduce_max_sync(peers, level);
      if ((threadIdx.x & 31u) == __ffs(peers) - 1) atomicMax(levels + id, high);
    };
    send(left);
    send(right);
    // Publish both maxima with one release fence. Each AND counter's
    // RMW chain carries it to the acquire load that observes zero.
    cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_device);
    if (!GroupInputs || left >= g.first_and)
      detail::DeviceAtomic(pending[left]).fetch_sub(1u, cuda::memory_order_relaxed);
    if (!GroupInputs || right >= g.first_and)
      detail::DeviceAtomic(pending[right]).fetch_sub(1u, cuda::memory_order_relaxed);
    return true;
  }
};

__global__ void forward_levels(AigView g, std::uint32_t* level, std::uint32_t* next_tile,
                               std::uint32_t* fallback) {
  detail::tile_traverse<false, 512>(g.node_count, g.first_and, next_tile,
                                   ForwardLevel{g, level}, fallback);
}

template <bool GroupInputs>
__global__ void reverse_levels(AigView g, std::uint32_t* level, std::uint32_t* pending,
                               std::uint32_t* next_tile, std::uint32_t* fallback) {
  detail::tile_traverse<true, 512>(g.node_count, g.first_and, next_tile,
                                  ReverseLevel<GroupInputs>{g, level, pending}, fallback);
}

__global__ void check_order_range(AigView g, NodeId begin, std::uint32_t nodes,
                                  std::uint32_t first_po, std::uint32_t pos,
                                  std::uint32_t* found) {
  const auto i = detail::thread_index();
  if (i < nodes) {
    const NodeId node = begin + i;
    const Lit a = g.fanin0[node], b = g.fanin1[node];
    if (node < g.first_and) {
      if (a | b) atomicMin(found, node);
    } else if ((a >> 1) >= node || (b >> 1) >= node) {
      atomicMin(found + 1, node);
    }
  }
  if (i < pos && (g.pos[first_po + i] >> 1) >= g.node_count) atomicMin(found + 2, first_po + i);
}

__global__ void init_depth(AigView g, std::uint32_t* work) {
  const auto node = detail::thread_index();
  if (node < detail::kDepthCounters) work[node] = 0;
  if (node < g.node_count) work[detail::kDepthCounters + node] = node < g.first_and ? 0u : kLitInvalid;
}

__global__ void output_depth(AigView g, const std::uint32_t* level, std::uint32_t* depth) {
  const auto i = detail::thread_index();
  if (i < g.po_count) atomicMax(depth, level[g.pos[i] >> 1]);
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

namespace detail {

Status begin_order_check(std::uint32_t* found, cudaStream_t stream) {
  return check(cudaMemsetAsync(found, 0xff, kOrderWords * sizeof(*found), stream),
               "clear GPU order check");
}

Status check_order(AigView graph, NodeId begin, std::uint32_t nodes, std::uint32_t first_po,
                   std::uint32_t pos, std::uint32_t* found, cudaStream_t stream) {
  const auto items = std::max(nodes, pos);
  if (!items) return {};
  check_order_range<<<blocks(items), kBlockSize, 0, stream>>>(graph, begin, nodes, first_po, pos,
                                                             found);
  return check(cudaGetLastError(), "check GPU AIG order");
}

Result<void> finish_order_check(AigView graph, const std::uint32_t* found, cudaStream_t stream) {
  const auto failed = [](const Status& status) {
    return std::unexpected(Error{ErrorCode::kUnsupported, status.error()});
  };
  const auto rejected = [](std::string message) {
    return std::unexpected(Error{ErrorCode::kInvalidGraph, std::move(message)});
  };
  std::uint32_t first[kOrderWords];
  if (auto status = copy_and_wait(first, found, sizeof(first), cudaMemcpyDeviceToHost, stream);
      !status) return failed(status);
  if (first[0] != kLitInvalid)
    return rejected("non-AND node " + std::to_string(first[0]) + " has fanins");
  if (first[1] != kLitInvalid)
    return rejected("AND " + std::to_string(first[1]) + " has a fanin that is not below it");
  if (first[2] != kLitInvalid) {
    Lit output;
    if (auto status = copy_and_wait(&output, graph.pos + first[2], sizeof(output),
                                    cudaMemcpyDeviceToHost, stream); !status)
      return failed(status);
    return rejected("PO " + std::to_string(first[2]) + " refers to missing node " +
                    std::to_string(output >> 1));
  }
  return {};
}

std::size_t depth_words(std::size_t nodes) {
  return kDepthCounters + nodes + rank_scratch_words(nodes, false) + 1;
}

Status measure_depth(AigView graph, std::uint32_t* work, cudaStream_t stream,
                     std::uint32_t& depth) {
  const auto n = graph.node_count;
  auto* level = work + kDepthCounters;
  // work[0] is the tile counter, work[1] the stall flag, work[2] the depth.
  init_depth<<<blocks(std::max<std::uint32_t>(n, kDepthCounters)), kBlockSize, 0, stream>>>(
      graph, work);
  if (auto status = check(cudaGetLastError(), "init_depth"); !status) return status;
  const auto over_outputs = [&]() -> Status {
    if (!graph.po_count) return {};
    output_depth<<<blocks(graph.po_count), kBlockSize, 0, stream>>>(graph, level, work + 2);
    return check(cudaGetLastError(), "output_depth");
  };
  const auto ands = n - graph.first_and;
  if (ands) {
    forward_levels<<<tile_blocks(ands), kBlockSize, 0, stream>>>(graph, level, work, work + 1);
    if (auto status = check(cudaGetLastError(), "forward_levels"); !status) return status;
  }
  if (auto status = over_outputs(); !status) return status;
  std::uint32_t seen[2];
  if (auto status = copy_and_wait(seen, work + 1, sizeof(seen), cudaMemcpyDeviceToHost, stream);
      !status) return status;
  if (seen[0]) {
    auto* links = align_words(level + n);
    const RankView rank{graph, level, nullptr, links, nullptr,
                        reinterpret_cast<std::uint32_t*>(links + n)};
    std::uint32_t rounds = 0;
    bool acyclic = false;
    if (auto status = rank_levels(rank, stream, rounds, acyclic); !status) return status;
    if (!acyclic) return std::unexpected("GPU analysis found a cycle in the graph");
    if (auto status = check(cudaMemsetAsync(work + 2, 0, sizeof(*work), stream),
                            "clear GPU depth"); !status) return status;
    if (auto status = over_outputs(); !status) return status;
    if (auto status = copy_and_wait(seen + 1, work + 2, sizeof(*seen), cudaMemcpyDeviceToHost,
                                    stream); !status) return status;
  }
  depth = seen[1];
  return {};
}

Result<void> upload_checked(const Aig& g, DeviceAig& out, cudaStream_t stream) {
  const auto failed = [](const Status& status) {
    return std::unexpected(Error{ErrorCode::kUnsupported, status.error()});
  };
  // Also forgets the schedule of the graph that was here.
  out.set_resident({}, 0);
  if (auto shape = check_shape(g); !shape) return shape;
  if (g.pos.size() > std::numeric_limits<std::uint32_t>::max())
    return std::unexpected(Error{ErrorCode::kLimit, "too many primary outputs for GPU analysis"});
  const std::size_t n = g.num_nodes();
  if (auto status = out.storage_.reserve(input_words(n, g.pos.size())); !status)
    return failed(status);
  auto* data = out.storage_.data();
  auto* found = data + 2 * n + g.pos.size();
  const AigView view{data, data + n, data + 2 * n, g.num_nodes(), g.first_and(), g.num_pos()};
  const auto copy = [stream](Lit* dst, const std::vector<Lit>& src) -> Status {
    if (src.empty()) return {};
    return check(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(Lit),
                                 cudaMemcpyHostToDevice, stream), "upload GPU AIG");
  };
  const auto queued = [&]() -> Status {
    if (auto status = copy(data, g.fanin0); !status) return status;
    if (auto status = copy(data + n, g.fanin1); !status) return status;
    if (auto status = copy(data + 2 * n, g.pos); !status) return status;
    if (auto status = begin_order_check(found, stream); !status) return status;
    return check_order(view, 0, view.node_count, 0, view.po_count, found, stream);
  }();
  if (!queued) {
    // The copies read the caller's vectors.
    cudaStreamSynchronize(stream);
    return failed(queued);
  }
  if (auto ordered = finish_order_check(view, found, stream); !ordered) {
    cudaStreamSynchronize(stream);
    return ordered;
  }
  out.set_resident(view, 0);
  return {};
}

}  // namespace detail

Status upload_resident(const Aig& g, DeviceAig& out, cudaStream_t stream) {
  if (auto uploaded = detail::upload_checked(g, out, stream); !uploaded)
    return std::unexpected(uploaded.error().message);
  detail::WordBuffer work;
  const auto measured = [&]() -> Status {
    if (auto status = work.reserve(detail::depth_words(out.view_.node_count)); !status)
      return status;
    return detail::measure_depth(out.view_, work.data(), stream, out.depth_);
  }();
  if (!measured) out.set_resident({}, 0);
  return measured;
}

Status analyze(const DeviceAig& g, DeviceAnalysis& out, cudaStream_t stream) {
  const auto graph = g.view();
  const std::size_t n = graph.node_count;
  // A widths-only schedule has no node order for the level kernels.
  if (!n || g.level_begin_.empty() || (!g.and_by_level_ && n > graph.first_and))
    return std::unexpected("GPU graph has no uploaded schedule");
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
      while (steps < hi &&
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

namespace {

// Record where the ANDs of every key start, and the end of the last one.
__global__ void find_groups(const std::uint32_t* key, std::uint32_t ands, std::uint32_t* begin) {
  const auto i = detail::thread_index();
  if (i >= ands) return;
  for (auto k = i ? key[i - 1] + 1 : 0u; k <= key[i]; ++k) begin[k] = i;
  if (i + 1 == ands) begin[key[i] + 1] = ands;
}

__device__ void walk_nodes(AigView g, std::uint32_t* level, std::uint32_t* rev, std::uint32_t i,
                           std::uint32_t up, std::uint32_t up_end, std::uint32_t down,
                           std::uint32_t down_end) {
  if (level && i < up_end - up) {
    const NodeId node = g.first_and + up + i;
    level[node] = 1 + max(level[g.fanin0[node] >> 1], level[g.fanin1[node] >> 1]);
  }
  if (i < down_end - down) {
    const NodeId node = g.first_and + down + i;
    const auto above = rev[node] + 1;
    atomicMax(rev + (g.fanin0[node] >> 1), above);
    atomicMax(rev + (g.fanin1[node] >> 1), above);
  }
}

__global__ void walk_group(AigView g, std::uint32_t* level, std::uint32_t* rev, std::uint32_t up,
                           std::uint32_t up_end, std::uint32_t down, std::uint32_t down_end) {
  walk_nodes(g, level, rev, detail::thread_index(), up, up_end, down, down_end);
}

// One block takes `steps` consecutive groups, none wider than the block.
__global__ void walk_narrow(AigView g, std::uint32_t* level, std::uint32_t* rev,
                            const std::uint32_t* begin, std::uint32_t lo, std::uint32_t hi,
                            std::uint32_t steps) {
  for (std::uint32_t i = 0; i < steps; ++i, ++lo, --hi) {
    walk_nodes(g, level, rev, threadIdx.x, begin[lo], begin[lo + 1], begin[hi - 1], begin[hi]);
    __syncthreads();
  }
}

// Both level directions of a graph whose AND IDs are sorted by key, one group at a time.
Status walk_groups(AigView graph, std::uint32_t* data, detail::WordBuffer& scratch,
                   const RankSeed& seed, cudaStream_t stream) {
  using detail::blocks;
  using detail::kBlockSize;
  const std::size_t n = graph.node_count;
  const auto ands = graph.node_count - graph.first_and;
  if (!ands) return {};
  auto* level = data + n;
  auto* rev = data + 2 * n;
  std::uint32_t last = 0;
  if (auto status = detail::copy_and_wait(&last, seed.and_key + ands - 1, sizeof(last),
                                          cudaMemcpyDeviceToHost, stream); !status) return status;
  std::vector<std::uint32_t> begin(std::size_t{last} + 2);
  if (auto status = scratch.reserve(begin.size()); !status) return status;
  find_groups<<<blocks(ands), kBlockSize, 0, stream>>>(seed.and_key, ands, scratch.data());
  if (auto status = detail::check(cudaGetLastError(), "group ANDs by level"); !status) return status;
  if (seed.exact) {
    if (auto status = detail::check(cudaMemcpyAsync(level + graph.first_and, seed.and_key,
                                                    std::size_t{ands} * sizeof(*level),
                                                    cudaMemcpyDeviceToDevice, stream),
                                    "copy ranked levels"); !status) return status;
    level = nullptr;
  }
  if (auto status = detail::copy_and_wait(begin.data(), scratch.data(),
                                          begin.size() * sizeof(begin[0]), cudaMemcpyDeviceToHost,
                                          stream); !status) return status;
  const auto width = [&](std::uint32_t lo, std::uint32_t hi) {
    return std::max(level ? begin[lo + 1] - begin[lo] : 0, begin[hi] - begin[hi - 1]);
  };
  for (std::uint32_t lo = 0, hi = last + 1; hi != 0;) {
    std::uint32_t steps = 0;
    while (steps < hi && width(lo + steps, hi - steps) <= kBlockSize) ++steps;
    if (steps) {
      walk_narrow<<<1, kBlockSize, 0, stream>>>(graph, level, rev, scratch.data(), lo, hi, steps);
    } else {
      steps = 1;
      walk_group<<<blocks(width(lo, hi)), kBlockSize, 0, stream>>>(
          graph, level, rev, begin[lo], begin[lo + 1], begin[hi - 1], begin[hi]);
    }
    lo += steps;
    hi -= steps;
  }
  return detail::check(cudaGetLastError(), "walk level groups");
}

// Fill both level directions of the analysis arrays without the tile walk.
Status rank_analysis(AigView graph, std::uint32_t* data, detail::WordBuffer& scratch,
                     const RankSeed* seed, cudaStream_t stream) {
  if (seed) return walk_groups(graph, data, scratch, *seed, stream);
  const std::size_t n = graph.node_count;
  if (auto status = scratch.reserve(detail::rank_scratch_words(n, true) + 1); !status)
    return status;
  auto* links = detail::align_words(scratch.data());
  const detail::RankView rank{graph, data + n, data + 2 * n, links, links + n,
                              reinterpret_cast<std::uint32_t*>(links + 2 * n)};
  std::uint32_t rounds = 0;
  bool acyclic = false;
  if (auto status = detail::rank_levels(rank, stream, rounds, acyclic); !status) return status;
  if (!acyclic) return std::unexpected("GPU analysis found a cycle in the graph");
  return {};
}

// Check both walks with one readback when reverse levels are needed right away.
// A follow-up checks the forward walk first and may never need the reverse walk.
Status finish_walk(AigView graph, std::uint32_t* data, detail::WordBuffer& scratch,
                   bool reverse, cudaStream_t stream, bool& ranked) {
  using detail::kBlockSize;
  const std::size_t n = graph.node_count;
  if (reverse) {
    auto* pending = data + 3 * n + 3;
    const auto ands = graph.node_count - graph.first_and;
    const auto workers = std::max(detail::tile_blocks(ands), detail::blocks(ands) / 2);
    const auto launch = [&]<bool GroupInputs>() {
      reverse_levels<GroupInputs><<<std::min(workers, 1024u), kBlockSize, 0, stream>>>(
          graph, data + 2 * n, pending, data + 3 * n + 2, data + 4 * n + 3);
    };
    if (ands >= (1u << 21)) launch.template operator()<true>();
    else launch.template operator()<false>();
    if (auto status = detail::check(cudaGetLastError(), "reverse_levels"); !status) return status;
  }
  // A stall means the frontier is too narrow to keep the tile workers busy.
  // Ranking does not depend on the frontier width.
  std::uint32_t stalled;
  if (auto status = detail::copy_and_wait(&stalled, data + 4 * n + 3, sizeof(stalled),
                                          cudaMemcpyDeviceToHost, stream); !status) return status;
  if (stalled) {
    ranked = true;
    if (auto status = rank_analysis(graph, data, scratch, nullptr, stream);
        !status) return status;
  }
  return {};
}

}  // namespace

Status analyze_resident(const DeviceAig& g, DeviceAnalysis& out, cudaStream_t stream,
                        ResidentLevels levels, const RankSeed* seed) {
  bool ranked = false;
  if (auto status = out.start_resident(g.view(), stream, levels, seed, nullptr, ranked); !status)
    return status;
  out.publish(g.revision_, ranked);
  return {};
}

Status DeviceAnalysis::start_resident(AigView graph, cudaStream_t stream, ResidentLevels levels,
                                      const RankSeed* seed, AnalysisView* followup, bool& ranked,
                                      const std::uint32_t* and_uses) {
  const std::size_t n = graph.node_count;
  if (!n) return std::unexpected("GPU graph is unavailable");
  view_ = {};
  revision_ = 0;
  ranked_revision_ = 0;
  if (auto status = storage_.reserve(4 * n + 4); !status) return status;
  auto* data = storage_.data();
  using detail::blocks;
  using detail::kBlockSize;
  init_resident_analysis<<<blocks(graph.node_count), kBlockSize, 0, stream>>>(graph, data, and_uses);
  if (auto status = detail::check(cudaGetLastError(), "init_resident_analysis"); !status)
    return status;
  const auto ands = graph.node_count - graph.first_and;
  // A seed means the graph was built from one whose walk stalled, and one
  // batch of replacements does not widen it. Ranking is exact either way.
  ranked = seed || levels == ResidentLevels::ranked;
  if (ands && !and_uses) {
    count_and_uses<<<blocks(ands), kBlockSize, 0, stream>>>(graph, data);
    if (auto status = detail::check(cudaGetLastError(), "count_and_uses"); !status) return status;
    if (!ranked) {
      auto* pending = data + 3 * n + 3;
      if (auto status = detail::check(cudaMemcpyAsync(pending, data, n * sizeof(*data),
                                      cudaMemcpyDeviceToDevice, stream), "copy GPU AND uses");
          !status) return status;
    }
  }
  if (ranked) {
    if (auto status = rank_analysis(graph, data, rank_scratch_, seed, stream); !status)
      return status;
  } else if (ands) {
    // Grow beyond the small grid only when there are two tiles per worker.
    // Claiming every tile up front disables stall detection on narrow graphs.
    // The reverse walk tolerates more workers while its atomics are in flight.
    const auto workers = std::max(detail::tile_blocks(ands), blocks(ands) / 2);
    forward_levels<<<std::min(workers, 256u), kBlockSize, 0, stream>>>(
        graph, data + n, data + 3 * n + 1, data + 4 * n + 3);
    if (auto status = detail::check(cudaGetLastError(), "forward_levels"); !status) return status;
    if (auto status = finish_walk(graph, data, rank_scratch_, !followup, stream, ranked);
        !status) return status;
  }
  if (graph.po_count) {
    count_outputs<<<blocks(graph.po_count), kBlockSize, 0, stream>>>(graph, data);
    if (auto status = detail::check(cudaGetLastError(), "count_outputs"); !status) return status;
  }
  if (followup && !ranked) {
    *followup = {data, data + n, nullptr, data + 3 * n, graph.node_count};
  } else {
    view_ = {data, data + n, data + 2 * n, data + 3 * n, graph.node_count};
    if (followup) *followup = view_;
  }
  return {};
}

// Called only when the follow-up did not edit the graph. The saved pending
// counts precede the PO increments, so only AND fanouts need to signal.
Status DeviceAnalysis::finish_reverse(AigView graph, cudaStream_t stream, bool& ranked) {
  const std::size_t n = graph.node_count;
  auto* data = storage_.data();
  if (auto status = finish_walk(graph, data, rank_scratch_, true, stream, ranked); !status)
    return status;
  view_ = {data, data + n, data + 2 * n, data + 3 * n, graph.node_count};
  return {};
}

namespace detail {

Status rank_unordered(std::span<const Lit> fanin0, std::span<const Lit> fanin1, NodeId first_and,
                      std::vector<std::uint32_t>& level, bool& acyclic) {
  const std::size_t n = fanin0.size();
  acyclic = true;
  level.assign(n, 0);
  if (fanin1.size() != n || first_and > n) return std::unexpected("rank input is malformed");
  if (!n) return {};
  WordBuffer graph, scratch;
  if (auto status = graph.reserve(3 * n); !status) return status;
  if (auto status = scratch.reserve(rank_scratch_words(n, false) + 1); !status) return status;
  auto* data = graph.data();
  if (auto status = check(cudaMemcpy(data, fanin0.data(), n * sizeof(Lit), cudaMemcpyHostToDevice),
                          "upload rank fanins"); !status) return status;
  if (auto status = check(cudaMemcpy(data + n, fanin1.data(), n * sizeof(Lit),
                                     cudaMemcpyHostToDevice), "upload rank fanins"); !status)
    return status;
  auto* links = align_words(scratch.data());
  const RankView rank{{data, data + n, nullptr, static_cast<std::uint32_t>(n), first_and, 0},
                      data + 2 * n, nullptr, links, nullptr,
                      reinterpret_cast<std::uint32_t*>(links + n)};
  std::uint32_t rounds = 0;
  if (auto status = rank_levels(rank, nullptr, rounds, acyclic); !status) return status;
  if (!acyclic) return {};  // the levels are partial
  return copy_and_wait(level.data(), data + 2 * n, n * sizeof(std::uint32_t),
                       cudaMemcpyDeviceToHost, nullptr);
}

}  // namespace detail

Status prepare_schedule(DeviceAig& g, const DeviceAnalysis& a, cudaStream_t stream,
                        bool build_order) {
  const auto graph = g.view();
  if (!graph.node_count || !a.view().node_count || a.revision_ != g.revision_) {
    return std::unexpected("GPU schedule requires analysis of the current graph");
  }
  if (!g.level_begin_.empty() && (!build_order || g.and_by_level_)) return {};
  const auto ands = graph.node_count - graph.first_and;
  if (ands == 0) {
    g.level_begin_.assign(1, 0);
    return {};
  }
  const std::size_t levels = std::size_t{g.depth()} + 1;
  if (auto status = g.schedule_.reserve(build_order ? ands + 2 * levels : levels); !status)
    return status;
  auto* nodes = g.schedule_.data();
  auto* offsets = nodes + (build_order ? ands : 0);
  auto* next = offsets + levels;
  const auto count_words = build_order ? 2 * levels : levels;
  std::size_t temp_bytes = 0;
  const auto scan = [&](void* temp) {
    return detail::check(cub::DeviceScan::InclusiveSum(temp, temp_bytes, offsets, offsets,
                                                      levels, stream),
                         "prefix scan GPU level counts");
  };
  if (auto status = scan(nullptr); !status) return status;
  if (auto status = g.schedule_scan_.reserve((temp_bytes + 3) / 4); !status) return status;
  if (auto status = detail::check(cudaMemsetAsync(offsets, 0, count_words * sizeof(*offsets),
                                                 stream), "initialize GPU level counts");
      !status) return status;
  using detail::blocks;
  using detail::kBlockSize;
  count_levels<<<blocks(ands), kBlockSize, 0, stream>>>(graph, a.view().level, g.depth(), offsets);
  if (auto status = detail::check(cudaGetLastError(), "count_levels"); !status) return status;
  if (auto status = scan(g.schedule_scan_.data()); !status) return status;
  if (build_order) {
    place_nodes<<<blocks(ands), kBlockSize, 0, stream>>>(graph, a.view().level, g.depth(),
                                                       offsets, next, nodes);
    if (auto status = detail::check(cudaGetLastError(), "place_nodes"); !status) return status;
  }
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
  if (build_order) {
    g.and_by_level_ = nodes;
    g.device_level_begin_ = offsets;
  }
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
