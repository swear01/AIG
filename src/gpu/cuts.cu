#include "alap.cuh"
#include "internal.cuh"
#include "tiles.cuh"

#include <algorithm>
#include <limits>
#include <utility>

#include <cub/device/device_scan.cuh>

namespace aig::gpu {
namespace {

constexpr std::size_t kStoredCutsPerNode = kMaxCutsPerNode - 1;
constexpr std::size_t kLeafPlanes = kStoredCutsPerNode * kMaxCutLeaves;
constexpr std::size_t kCutPlanes = kLeafPlanes + kStoredCutsPerNode + 1;
static_assert(kMaxCutLeaves == 4 && kMaxCutsPerNode > 1);
// One block enumerates a whole narrow level, one thread per node.
static_assert(detail::kCutWarpWidth <= detail::kBlockSize);

using LocalCut = detail::PackedCut;

__host__ __device__ constexpr std::uint32_t pack(unsigned size, unsigned value,
                                                  unsigned truth) {
  return (size << 26) | (value << 16) | truth;
}

__host__ __device__ constexpr unsigned size_of(std::uint32_t meta) { return meta >> 26; }
__host__ __device__ constexpr unsigned value_of(std::uint32_t meta) { return (meta >> 16) & 1023u; }
__host__ __device__ constexpr unsigned truth_of(std::uint32_t meta) { return meta & 0xFFFFu; }

__host__ __device__ LocalCut trivial(NodeId node) {
  return node == 0 ? LocalCut{{}, pack(0, 1001, 0)}
                   : LocalCut{{node}, pack(1, 1001, 0xAAAA)};
}

struct CutArrays {
  NodeId* leaves;
  std::uint32_t* metadata;
  std::uint32_t* count;
  std::uint32_t n;

  __host__ __device__ LocalCut load(NodeId node, unsigned slot) const {
    return load_at(node, slot, node);
  }

  template <bool kPacked = false>
  __host__ __device__ LocalCut load_at(NodeId node, unsigned slot, NodeId physical) const {
    if (slot == 0) return trivial(node);
    const std::size_t plane = slot - 1;
    if constexpr (kPacked) {
      return reinterpret_cast<const LocalCut*>(leaves)[
          std::size_t{physical} * kStoredCutsPerNode + plane];
    } else {
      LocalCut cut;
      for (unsigned i = 0; i < kMaxCutLeaves; ++i) {
        cut.leaves[i] = leaves[(plane * kMaxCutLeaves + i) * n + physical];
      }
      cut.meta = metadata[plane * n + physical];
      return cut;
    }
  }

  template <bool kPacked = false>
  __host__ __device__ void store(NodeId node, unsigned slot, const LocalCut& cut) const {
    const std::size_t plane = slot - 1;
    if constexpr (kPacked) {
      reinterpret_cast<LocalCut*>(leaves)[std::size_t{node} * kStoredCutsPerNode + plane] = cut;
    } else {
      for (unsigned i = 0; i < kMaxCutLeaves; ++i) {
        leaves[(plane * kMaxCutLeaves + i) * n + node] = cut.leaves[i];
      }
      metadata[plane * n + node] = cut.meta;
    }
  }
};

__global__ void init_cuts(CutArrays cuts, NodeId first_and) {
  const NodeId node = detail::thread_index();
  if (node >= first_and) return;
  cuts.count[node] = 1;
}

// Swap adjacent variables of a replicated four-variable truth table.
__host__ __device__ constexpr unsigned swap_adjacent(unsigned table, int i) {
  switch (i) {
    case 0: return (table & 0x9999) | ((table & 0x2222) << 1) | ((table & 0x4444) >> 1);
    case 1: return (table & 0xC3C3) | ((table & 0x0C0C) << 2) | ((table & 0x3030) >> 2);
    default: return (table & 0xF00F) | ((table & 0x00F0) << 4) | ((table & 0x0F00) >> 4);
  }
}

constexpr unsigned stretch_bits(unsigned table, int size, unsigned positions) {
  int var = size - 1;
  for (int i = 3; i >= 0; --i) {
    if ((positions >> i) & 1u) {
      for (int j = var; j < i; ++j) table = swap_adjacent(table, j);
      --var;
    }
  }
  return table;
}

struct StretchTable {
  std::uint16_t entries[15][256]{};
};

constexpr StretchTable make_stretch_table() {
  StretchTable result;
  for (unsigned mask = 0; mask < 15; ++mask) {
    unsigned size = 0;
    for (unsigned bits = mask; bits; bits &= bits - 1) ++size;
    const auto period = 1u << size;
    for (unsigned truth = 0; truth < 256; ++truth) {
      unsigned repeated = 0;
      for (unsigned i = 0; i < 16; i += period)
        repeated |= (truth & ((1u << period) - 1)) << i;
      result.entries[mask][truth] = stretch_bits(repeated, size, mask);
    }
  }
  return result;
}

__device__ const StretchTable kStretched = make_stretch_table();

__device__ unsigned stretch(unsigned table, unsigned positions) {
  return positions == 15 ? table : kStretched.entries[positions][table & 255u];
}

__device__ unsigned variable_mask(int i) {
  switch (i) {
    case 0: return 0x5555;
    case 1: return 0x3333;
    case 2: return 0x0F0F;
    default: return 0x00FF;
  }
}

// A union of more than four signature bits cannot fit in four leaves. Colliding
// low bits only hide extra leaves, so a passing pair is still merged in order.
__device__ unsigned signature(const LocalCut& cut) {
  unsigned sign = 0;
  const unsigned n = size_of(cut.meta);
#pragma unroll
  for (unsigned i = 0; i < kMaxCutLeaves; ++i)
    if (i < n) sign |= 1u << (cut.leaves[i] & 31u);
  return sign;
}

__device__ bool merge(const LocalCut& left, const LocalCut& right, unsigned inv0,
                      unsigned inv1, const std::uint32_t* fanout, LocalCut& out) {
  const int left_size = size_of(left.meta), right_size = size_of(right.meta);
  unsigned pos0 = 0, pos1 = 0;
  int size = 0;
  if (left_size == 4 || right_size == 4) {
    const bool left_full = left_size == 4;
    const auto& full = left_full ? left : right;
    const auto& other = left_full ? right : left;
    const int other_size = left_full ? right_size : left_size;
    unsigned matched = 0;
    if (other_size == 4) {
      if (full.leaves[0] != other.leaves[0] || full.leaves[1] != other.leaves[1] ||
          full.leaves[2] != other.leaves[2] || full.leaves[3] != other.leaves[3]) return false;
      matched = 15;
    } else {
      int index = 0;
      for (int i = 0; i < 4 && index < other_size; ++i) {
        if (full.leaves[i] == other.leaves[index]) {
          ++index;
          matched |= 1u << i;
        }
      }
      if (index != other_size) return false;
    }
    for (int i = 0; i < 4; ++i) out.leaves[i] = full.leaves[i];
    size = 4;
    pos0 = left_full ? 15 : matched;
    pos1 = left_full ? matched : 15;
  } else {
    int p = 0, q = 0;
    while (p < left_size || q < right_size) {
      if (size == kMaxCutLeaves) return false;
      const NodeId x = p < left_size ? left.leaves[p] : kMaxNodeId;
      const NodeId y = q < right_size ? right.leaves[q] : kMaxNodeId;
      if (x <= y) {
        pos0 |= 1u << size;
        ++p;
      }
      if (y <= x) {
        pos1 |= 1u << size;
        ++q;
      }
      out.leaves[size++] = min(x, y);
    }
  }
  unsigned truth = stretch(truth_of(left.meta) ^ inv0, pos0) &
                   stretch(truth_of(right.meta) ^ inv1, pos1);

  unsigned kept = 0;
  for (int i = 0; i < size; ++i) {
    const unsigned mask = variable_mask(i);
    if ((truth & mask) != ((truth >> (1 << i)) & mask)) kept |= 1u << i;
  }

  int support = 0;
  unsigned value = 0, ones = 0;
  for (int i = 0; i < size; ++i) {
    if ((kept >> i) & 1u) {
      for (int j = i - 1; j >= support; --j) truth = swap_adjacent(truth, j);
      const NodeId leaf = out.leaves[i];
      out.leaves[support++] = leaf;
      const unsigned f = fanout[leaf];
      value += min(f, 1000u);
      ones += f == 1;
    }
  }
  for (unsigned i = support; i < kMaxCutLeaves; ++i) out.leaves[i] = 0;
  value = support < 2 ? 1001 : ones == 4 ? 1 : min(value, 1000u);
  out.meta = pack(support, value, truth);
  return true;
}

__device__ bool subset(const LocalCut& a, const LocalCut& b) {
  unsigned j = 0;
  const unsigned size = size_of(b.meta);
  for (unsigned i = 0; i < size_of(a.meta); ++i) {
    while (j < size && b.leaves[j] < a.leaves[i]) ++j;
    if (j == size || b.leaves[j] != a.leaves[i]) return false;
    ++j;
  }
  return true;
}

__device__ unsigned eviction_priority(std::uint32_t meta) {
  const unsigned size = size_of(meta);
  const unsigned group = size > 2 ? 0 : size == 2 ? 1 : 2;
  return (group << 10) + value_of(meta);
}

__device__ void save_cut(LocalCut* cuts, unsigned& count, const LocalCut& candidate) {
  const unsigned new_size = size_of(candidate.meta);
  unsigned i = 0;
  while (i < count) {
    const unsigned stored_size = size_of(cuts[i].meta);
    if (stored_size <= new_size && subset(cuts[i], candidate)) return;
    if (new_size < stored_size && subset(candidate, cuts[i])) {
      cuts[i] = cuts[--count];
    } else {
      ++i;
    }
  }
  if (count < kMaxCutsPerNode - 1) {
    cuts[count++] = candidate;
    return;
  }
  unsigned victim = 0;
  for (unsigned j = 1; j < count; ++j) {
    if (eviction_priority(cuts[j].meta) < eviction_priority(cuts[victim].meta)) victim = j;
  }
  cuts[victim] = candidate;
}

// Same deletions as save_cut. Subset tests run one slot per lane, then lane 0
// replays the swap-with-last walk so the stored order does not change.
__device__ void save_cut_warp(LocalCut* cuts, unsigned& count, const LocalCut& candidate,
                              unsigned lane) {
  constexpr unsigned mask = 0xffffffffu;
  const unsigned new_size = size_of(candidate.meta);
  const bool mine = lane < count;
  const LocalCut slot = cuts[mine ? lane : 0];
  const unsigned stored_size = mine ? size_of(slot.meta) : 0;
  const bool drop = mine && stored_size <= new_size && subset(slot, candidate);
  const bool replace = mine && new_size < stored_size && subset(candidate, slot);
  unsigned drop_m = __ballot_sync(mask, drop);
  unsigned repl_m = __ballot_sync(mask, replace);
  // Every lane has read its slot before lane 0 starts rewriting the array.
  __syncwarp(mask);
  if (lane != 0) return;
  unsigned i = 0;
  while (i < count) {
    const unsigned bit_i = 1u << i;
    if (drop_m & bit_i) return;
    if (repl_m & bit_i) {
      const unsigned last = --count;
      cuts[i] = cuts[last];
      const unsigned bit_last = 1u << last;
      drop_m = (drop_m & ~bit_i & ~bit_last) | ((drop_m & bit_last) ? bit_i : 0);
      repl_m = (repl_m & ~bit_i & ~bit_last) | ((repl_m & bit_last) ? bit_i : 0);
    } else {
      ++i;
    }
  }
  if (count < kMaxCutsPerNode - 1) {
    cuts[count++] = candidate;
    return;
  }
  unsigned victim = 0;
  for (unsigned j = 1; j < count; ++j)
    if (eviction_priority(cuts[j].meta) < eviction_priority(cuts[victim].meta)) victim = j;
  cuts[victim] = candidate;
}

#include "top_down.cuh"

template <bool Remap = false>
__device__ unsigned enumerate_node(const std::uint32_t* fanout, CutArrays cuts,
                                   NodeId node, Lit l0, Lit l1,
                                   unsigned left_count, unsigned right_count,
                                   const NodeId* place = nullptr) {
  const NodeId left = l0 >> 1, right = l1 >> 1;
  const unsigned inv0 = l0 & 1u ? 0xFFFFu : 0;
  const unsigned inv1 = l1 & 1u ? 0xFFFFu : 0;
  LocalCut stored[kMaxCutsPerNode - 1];
  unsigned count = 0;
  for (unsigned p = 0; p < left_count; ++p) {
    const LocalCut a = cuts.load_at<Remap>(left, p, Remap ? place[left] : left);
    const unsigned sign_a = signature(a);
    for (unsigned q = 0; q < right_count; ++q) {
      const LocalCut b = cuts.load_at<Remap>(right, q, Remap ? place[right] : right);
      if (__popc(sign_a | signature(b)) > 4) continue;
      LocalCut candidate;
      if (!merge(a, b, inv0, inv1, fanout, candidate)) continue;
      if (size_of(candidate.meta) == 0) {
        cuts.store<Remap>(node, 1, candidate);
        return 2;
      }
      save_cut(stored, count, candidate);
    }
  }
  for (unsigned slot = 0; slot < count; ++slot) cuts.store<Remap>(node, slot + 1, stored[slot]);
  return count + 1;
}

__device__ void enumerate_node(AigView g, const std::uint32_t* fanout, CutArrays cuts,
                               NodeId node) {
  const Lit l0 = g.fanin0[node], l1 = g.fanin1[node];
  cuts.count[node] = enumerate_node(fanout, cuts, node, l0, l1,
                                   cuts.count[l0 >> 1], cuts.count[l1 >> 1]);
}

__global__ void enumerate_level(AigView g, const std::uint32_t* fanout, CutArrays cuts,
                                const NodeId* nodes, std::uint32_t node_count) {
  const auto i = detail::thread_index();
  if (i < node_count) enumerate_node(g, fanout, cuts, nodes[i]);
}

// A warp merges four rows of fanin cut pairs in parallel. Its first lane
// applies the dominance and replacement rules in pair order.
constexpr unsigned kCutLanes = 32;
constexpr unsigned kRowsPerWarp = kCutLanes / kMaxCutsPerNode;
static_assert(kCutLanes % kMaxCutsPerNode == 0);
static_assert(detail::kBlockSize % kCutLanes == 0);
__device__ void enumerate_warp(AigView g, const std::uint32_t* fanout, CutArrays cuts,
                               NodeId node, LocalCut* scratch) {
  const auto base = threadIdx.x & ~31u;
  const auto lane = threadIdx.x & 31u;
  const auto pair_col = lane % kMaxCutsPerNode;
  const auto pair_row = lane / kMaxCutsPerNode;
  constexpr unsigned mask = 0xffffffffu;
  const Lit l0 = g.fanin0[node], l1 = g.fanin1[node];
  const NodeId left = l0 >> 1, right = l1 >> 1;
  const unsigned inv0 = l0 & 1u ? 0xFFFFu : 0;
  const unsigned inv1 = l1 & 1u ? 0xFFFFu : 0;
  const unsigned left_count = cuts.count[left], right_count = cuts.count[right];
  const LocalCut b = pair_col < right_count ? cuts.load(right, pair_col) : LocalCut{};
  const unsigned sign_b = signature(b);
  __shared__ LocalCut warp_cuts[detail::kBlockSize / 32][kMaxCutsPerNode - 1];
  LocalCut* stored = warp_cuts[threadIdx.x / 32];
  unsigned count = 0;
  bool constant = false;
  for (unsigned p = 0; p < left_count; p += kRowsPerWarp) {
    LocalCut candidate;
    const bool in_range = pair_col < right_count && p + pair_row < left_count;
    const LocalCut a = in_range ? cuts.load(left, p + pair_row) : LocalCut{};
    const bool valid = in_range && __popc(signature(a) | sign_b) <= 4 &&
                       merge(a, b, inv0, inv1, fanout, candidate);
    if (valid) scratch[threadIdx.x] = candidate;
    const unsigned valid_pairs = __ballot_sync(mask, valid);
    __syncwarp(mask);
    for (unsigned pairs = valid_pairs; pairs; pairs &= pairs - 1) {
      const unsigned index = __ffs(static_cast<int>(pairs)) - 1;
      const LocalCut c = scratch[base + index];
      if (size_of(c.meta) == 0) {
        if (lane == 0) {
          stored[0] = c;
          count = 1;
        }
        __syncwarp(mask);
        count = __shfl_sync(mask, count, 0);
        constant = true;
        break;
      }
      save_cut_warp(stored, count, c, lane);
      __syncwarp(mask);
      count = __shfl_sync(mask, count, 0);
    }
    if (constant) break;
    __syncwarp(mask);
  }
  if (lane == 0) {
    for (unsigned slot = 0; slot < count; ++slot) cuts.store(node, slot + 1, stored[slot]);
    cuts.count[node] = count + 1;
  }
  // The next node reuses this warp's shared cut array.
  __syncwarp(mask);
}

// Two nodes per warp, one per half. Each half merges two rows of fanin cut pairs at a time and
// replays the same dominance rules in pair order, so the serial replays of both nodes share one
// instruction stream.
constexpr unsigned kPairedLanes = 16;
// Levels narrower than this keep one node per warp so that enough blocks still fill the GPU.
constexpr std::uint32_t kPairedMinWidth = 8192;

struct CutSlots {
  NodeId* place;
  const NodeId* free_slots;
  unsigned begin;
  unsigned capacity;
};

template <unsigned kHalfLanes, bool kRemap = false>
__global__ void enumerate_wide(AigView g, const std::uint32_t* fanout, CutArrays cuts,
                               const NodeId* nodes, std::uint32_t node_count,
                               CutSlots slots = {}) {
  constexpr unsigned mask = 0xffffffffu;
  constexpr unsigned kHalfRows = kHalfLanes / kMaxCutsPerNode;
  constexpr unsigned kNodesPerWarp = 32 / kHalfLanes;
  constexpr unsigned half_mask = kHalfLanes == 32 ? 0xffffffffu : (1u << kHalfLanes) - 1;
  static_assert(kHalfLanes % kMaxCutsPerNode == 0 && kMaxCutsPerNode <= 8);
  __shared__ LocalCut scratch[detail::kBlockSize];
  __shared__ LocalCut warp_cuts[detail::kBlockSize / 32][kNodesPerWarp][kMaxCutsPerNode - 1];
  const unsigned lane = threadIdx.x & 31u;
  const unsigned half = lane / kHalfLanes;
  const unsigned half_lane = lane % kHalfLanes;
  const unsigned half_base = threadIdx.x & ~(kHalfLanes - 1);
  const unsigned pair_col = half_lane % kMaxCutsPerNode;
  const unsigned pair_row = half_lane / kMaxCutsPerNode;
  const auto index = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * kNodesPerWarp + half;
  const bool has_node = index < node_count;
  const NodeId node = has_node ? nodes[index] : 0;
  LocalCut* stored = warp_cuts[threadIdx.x / 32][half];
  const Lit l0 = has_node ? g.fanin0[node] : 0, l1 = has_node ? g.fanin1[node] : 0;
  const NodeId left = l0 >> 1, right = l1 >> 1;
  const unsigned inv0 = l0 & 1u ? 0xFFFFu : 0;
  const unsigned inv1 = l1 & 1u ? 0xFFFFu : 0;
  NodeId left_slot = left, right_slot = right;
  if constexpr (kRemap) {
    if (has_node) {
      left_slot = slots.place[left];
      right_slot = slots.place[right];
    }
  }
  const unsigned left_count = has_node ? cuts.count[left_slot] : 0;
  const unsigned right_count = has_node ? cuts.count[right_slot] : 0;
  const LocalCut b = pair_col < right_count
      ? cuts.load_at<kRemap>(right, pair_col, right_slot) : LocalCut{};
  const unsigned sign_b = signature(b);
  unsigned count = 0;
  bool constant = false;
  const unsigned rounds = __reduce_max_sync(mask, left_count);
  for (unsigned p = 0; p < rounds; p += kHalfRows) {
    LocalCut candidate;
    const bool in_range = !constant && pair_col < right_count && p + pair_row < left_count;
    const LocalCut a = in_range ? cuts.load_at<kRemap>(left, p + pair_row, left_slot) : LocalCut{};
    const bool valid = in_range && __popc(signature(a) | sign_b) <= 4 &&
                       merge(a, b, inv0, inv1, fanout, candidate);
    if (valid) scratch[threadIdx.x] = candidate;
    const unsigned valid_all = __ballot_sync(mask, valid);
    __syncwarp(mask);
    unsigned pairs = (valid_all >> (half * kHalfLanes)) & half_mask;
    const unsigned steps = __reduce_max_sync(mask, static_cast<unsigned>(__popc(pairs)));
    for (unsigned step = 0; step < steps; ++step) {
      const bool go = pairs != 0 && !constant;
      LocalCut c{};
      if (go) {
        const unsigned at = __ffs(static_cast<int>(pairs)) - 1;
        c = scratch[half_base + at];
        pairs &= pairs - 1;
      }
      const bool is_constant = go && size_of(c.meta) == 0;
      if (is_constant) constant = true;
      // Subset tests run one slot per lane, then the first lane of each half replays the
      // swap-with-last walk so the stored order does not change.
      const bool test = go && !constant;
      const unsigned new_size = size_of(c.meta);
      const bool mine = test && half_lane < count;
      const LocalCut slot = stored[mine ? half_lane : 0];
      const unsigned stored_size = mine ? size_of(slot.meta) : 0;
      const bool drop = mine && stored_size <= new_size && subset(slot, c);
      const bool replace = mine && new_size < stored_size && subset(c, slot);
      unsigned drop_m = (__ballot_sync(mask, drop) >> (half * kHalfLanes)) & 0xffu;
      unsigned repl_m = (__ballot_sync(mask, replace) >> (half * kHalfLanes)) & 0xffu;
      __syncwarp(mask);
      if (half_lane == 0 && is_constant) {
        stored[0] = c;
        count = 1;
      }
      if (half_lane == 0 && test) {
        unsigned i = 0;
        bool dropped = false;
        while (i < count) {
          const unsigned bit_i = 1u << i;
          if (drop_m & bit_i) {
            dropped = true;
            break;
          }
          if (repl_m & bit_i) {
            const unsigned last = --count;
            stored[i] = stored[last];
            const unsigned bit_last = 1u << last;
            drop_m = (drop_m & ~bit_i & ~bit_last) | ((drop_m & bit_last) ? bit_i : 0);
            repl_m = (repl_m & ~bit_i & ~bit_last) | ((repl_m & bit_last) ? bit_i : 0);
          } else {
            ++i;
          }
        }
        if (!dropped) {
          if (count < kMaxCutsPerNode - 1) {
            stored[count++] = c;
          } else {
            unsigned victim = 0;
            for (unsigned j = 1; j < count; ++j)
              if (eviction_priority(stored[j].meta) < eviction_priority(stored[victim].meta))
                victim = j;
            stored[victim] = c;
          }
        }
      }
      __syncwarp(mask);
      count = __shfl_sync(mask, count, half * kHalfLanes);
    }
    __syncwarp(mask);
  }
  if (half_lane == 0 && has_node) {
    NodeId physical = node;
    if constexpr (kRemap) {
      const auto at = slots.begin + index;
      physical = slots.free_slots[at < slots.capacity ? at : at - slots.capacity];
      slots.place[node] = physical;
    }
    for (unsigned slot = 0; slot < count; ++slot) cuts.store<kRemap>(physical, slot + 1, stored[slot]);
    cuts.count[physical] = count + 1;
  }
}

// Consecutive layers that fit in one block only need a block-wide barrier.
__global__ void enumerate_narrow(AigView g, const std::uint32_t* fanout, CutArrays cuts,
                                 const NodeId* nodes, const std::uint32_t* begin,
                                 std::uint32_t level_count) {
  __shared__ LocalCut scratch[detail::kBlockSize];
  for (std::uint32_t level = 0; level < level_count; ++level) {
    for (auto i = begin[level] + threadIdx.x / kCutLanes; i < begin[level + 1];
         i += blockDim.x / kCutLanes) {
      enumerate_warp(g, fanout, cuts, nodes[i], scratch);
    }
    __syncthreads();
  }
}

__global__ void init_resident_cuts(CutArrays cuts, NodeId first_and, unsigned* next_tile,
                                  const std::uint8_t* required) {
  const auto node = detail::thread_index();
  if (node >= cuts.n) return;
  if (node < first_and || (required && !required[node])) {
    cuts.count[node] = 1;
  } else {
    cuts.count[node] = 0;
  }
  if (node == 0) *next_tile = 0;
}

struct EnumerateReady {
  AigView g;
  const std::uint32_t* fanout;
  CutArrays cuts;

  __device__ bool operator()(NodeId node) const {
    const Lit l0 = g.fanin0[node], l1 = g.fanin1[node];
    const auto left = detail::DeviceAtomic(cuts.count[l0 >> 1]).load(cuda::memory_order_acquire);
    const auto right = detail::DeviceAtomic(cuts.count[l1 >> 1]).load(cuda::memory_order_acquire);
    if (!left || !right) return false;
    const auto count = enumerate_node(fanout, cuts, node, l0, l1, left, right);
    detail::DeviceAtomic(cuts.count[node]).store(count, cuda::memory_order_release);
    return true;
  }
};

__global__ void enumerate_tiles(AigView g, const std::uint32_t* fanout, CutArrays cuts,
                                unsigned* next_tile) {
  detail::tile_traverse<false>(g.node_count, g.first_and, next_tile,
                              EnumerateReady{g, fanout, cuts});
}

// A warp owns a consecutive batch in topological order. Older dependencies
// already belong to running warps, and every pending lane can try again.
__global__ void enumerate_seeded_tiles(AigView graph, const std::uint32_t* fanout,
                                        CutArrays cuts, unsigned* next_tile) {
  constexpr unsigned kLanes = 32;
  constexpr unsigned kMask = 0xffffffffu;
  const unsigned lane = threadIdx.x % kLanes;
  const auto ands = graph.node_count - graph.first_and;
  const EnumerateReady step{graph, fanout, cuts};
  for (;;) {
    unsigned first = lane == 0 ? atomicAdd(next_tile, kLanes) : 0;
    first = __shfl_sync(kMask, first, 0);
    if (first >= ands) return;
    const auto offset = first + lane;
    const auto node = graph.first_and + offset;
    bool pending = offset < ands && !cuts.count[node];
    while (__any_sync(kMask, pending)) {
      if (pending) pending = !step(node);
    }
  }
}
constexpr unsigned kScheduleShards = 64;

// A reverse level outside the PO depth leaves the AND out of both histograms.
__device__ unsigned alap_layer(AnalysisView a, NodeId node, unsigned depth) {
  const auto reverse = a.rev_level[node];
  return reverse && reverse <= depth ? depth - reverse : depth;
}

__global__ void init_last_layer(AigView g, AnalysisView a, unsigned depth, unsigned* last) {
  const auto i = detail::thread_index();
  const auto node = i + g.first_and;
  if (node < g.node_count) last[i] = alap_layer(a, node, depth);
}

__global__ void find_last_layer(AigView g, AnalysisView a, unsigned depth, unsigned* last) {
  const auto node = detail::thread_index() + g.first_and;
  if (node >= g.node_count) return;
  const auto layer = alap_layer(a, node, depth);
  if (layer == depth) return;
  const NodeId left = g.fanin0[node] >> 1, right = g.fanin1[node] >> 1;
  if (left >= g.first_and) atomicMax(last + (left - g.first_and), layer);
  if (right >= g.first_and) atomicMax(last + (right - g.first_and), layer);
}

// Reserve one consecutive range per group of warp lanes using the same bucket.
__device__ unsigned bucket_add(unsigned* counts, unsigned bucket) {
  const unsigned group = __match_any_sync(__activemask(), bucket);
  const unsigned lane = threadIdx.x & 31u;
  const unsigned leader = __ffs(group) - 1;
  const unsigned base = lane == leader ? atomicAdd(counts + bucket, __popc(group)) : 0;
  return __shfl_sync(group, base, leader) + __popc(group & ((1u << lane) - 1));
}

template <bool kScatter>
__global__ void bucket_layers(AigView g, AnalysisView a, unsigned depth, const unsigned* last,
                              unsigned* counts, const unsigned* prefix, NodeId* schedule) {
  const auto i = detail::thread_index();
  const auto node = i + g.first_and;
  if (node >= g.node_count) return;
  const auto layer = alap_layer(a, node, depth);
  if (layer == depth) return;
  const auto shard = blockIdx.x / (gridDim.x / kScheduleShards + 1);
  const auto first_bucket = layer * kScheduleShards + shard;
  const auto last_bucket = (depth + last[i]) * kScheduleShards + shard;
  const auto first = bucket_add(counts, first_bucket);
  const auto end = bucket_add(counts, last_bucket);
  if constexpr (kScatter) {
    schedule[(first_bucket ? prefix[first_bucket - 1] : 0) + first] = node;
    schedule[prefix[last_bucket - 1] + end] = node;
  }
}

__global__ void layer_offsets(const unsigned* prefix, unsigned depth, unsigned ands,
                              unsigned* offsets) {
  const auto i = detail::thread_index();
  if (i > depth) return;
  offsets[i] = i ? prefix[i * kScheduleShards - 1] : 0;
  offsets[depth + 1 + i] = prefix[(depth + i) * kScheduleShards - 1] - ands;
}

__global__ void init_slot_ring(NodeId* free_slots, unsigned capacity, unsigned* counts) {
  const auto i = detail::thread_index();
  if (i < capacity) free_slots[i] = i + 1;
  if (!i) counts[0] = 1;
}

__global__ void enumerate_alap_narrow(AigView g, const std::uint32_t* fanout, CutArrays cuts,
                                      const NodeId* order, const unsigned* begin,
                                      unsigned first, unsigned next, CutSlots slots) {
  const auto start = begin[first];
  for (auto layer = first; layer < next; ++layer) {
    const auto i = begin[layer] + threadIdx.x;
    if (i < begin[layer + 1]) {
      const auto root = order[i];
      const auto at = slots.begin + i - start;
      const auto physical = slots.free_slots[at < slots.capacity ? at : at - slots.capacity];
      const auto l = g.fanin0[root], r = g.fanin1[root];
      const auto nl = cuts.count[slots.place[l >> 1]], nr = cuts.count[slots.place[r >> 1]];
      cuts.count[physical] = enumerate_node<true>(fanout, cuts, physical, l, r, nl, nr, slots.place);
      slots.place[root] = physical;
    }
    __syncthreads();
  }
}

__global__ void recycle_layer(NodeId* free_slots, unsigned capacity, unsigned offset,
                              const NodeId* expired, unsigned size, const NodeId* place) {
  const auto i = detail::thread_index();
  if (i >= size) return;
  const auto at = offset + i;
  free_slots[at < capacity ? at : at - capacity] = place[expired[i]];
}

}  // namespace

std::expected<bool, std::string> detail::AlapCuts::prepare(AigView g, AnalysisView a,
                                                      unsigned depth, cudaStream_t stream) {
  reset_views();
  const auto ands = g.node_count - g.first_and;
  if (!depth || !ands) return false;
  if (depth > std::numeric_limits<int>::max() / (2 * kScheduleShards)) return false;
  const auto buckets = 2 * depth * kScheduleShards;
  const auto offset_words = 2 * (depth + 1);
  if (auto status = reserve(schedule, 2 * std::size_t{ands} + g.node_count + offset_words); !status)
    return std::unexpected(status.error());
  order = schedule.data();
  expired = order + ands;
  place = expired + ands;
  auto* offsets = place + g.node_count;
  device_begin = offsets;
  {
    std::size_t scan_bytes = 0;
    auto scan_error = cub::DeviceScan::InclusiveSum(nullptr, scan_bytes,
        static_cast<unsigned*>(nullptr), static_cast<unsigned*>(nullptr), buckets, stream);
    if (auto status = check(scan_error, "size ALAP histogram scan"); !status) return std::unexpected(status.error());
    // Keep the CUB workspace aligned. The other temporary arrays only store words.
    const auto scan_words = (scan_bytes + 255) / 256 * 64;
    if (auto status = reserve(scratch, scan_words + ands + 2 * buckets); !status)
      return std::unexpected(status.error());
    auto* last = scratch.data() + scan_words;
    auto* counts = last + ands;
    auto* prefix = counts + buckets;
    const auto clear = [&] {
      return check(cudaMemsetAsync(counts, 0, buckets * sizeof(*counts), stream),
                   "clear ALAP schedule buckets");
    };
    if (auto status = clear(); !status) return std::unexpected(status.error());
    init_last_layer<<<blocks(ands), kBlockSize, 0, stream>>>(g, a, depth, last);
    if (auto status = check(cudaGetLastError(), "init ALAP last layers"); !status) return std::unexpected(status.error());
    find_last_layer<<<blocks(ands), kBlockSize, 0, stream>>>(g, a, depth, last);
    if (auto status = check(cudaGetLastError(), "find ALAP last layers"); !status) return std::unexpected(status.error());
    bucket_layers<false><<<blocks(ands), kBlockSize, 0, stream>>>(g, a, depth, last,
                                                                counts, nullptr, nullptr);
    if (auto status = check(cudaGetLastError(), "count ALAP schedule buckets"); !status) return std::unexpected(status.error());
    scan_error = cub::DeviceScan::InclusiveSum(scratch.data(), scan_bytes, counts, prefix,
                                              buckets, stream);
    if (auto status = check(scan_error, "scan ALAP schedule buckets"); !status) return std::unexpected(status.error());
    if (auto status = clear(); !status) return std::unexpected(status.error());
    bucket_layers<true><<<blocks(ands), kBlockSize, 0, stream>>>(g, a, depth, last,
                                                               counts, prefix, order);
    layer_offsets<<<blocks(depth + 1), kBlockSize, 0, stream>>>(prefix, depth, ands, offsets);
    if (auto status = check(cudaGetLastError(), "scatter ALAP schedule"); !status) return std::unexpected(status.error());
    std::vector<unsigned> host_offsets(offset_words);
    if (auto status = copy_and_wait(host_offsets.data(), offsets, offset_words * sizeof(*offsets),
                                   cudaMemcpyDeviceToHost, stream);
        !status) {
      cudaStreamSynchronize(stream);
      return std::unexpected(status.error());
    }
    begin.assign(host_offsets.begin(), host_offsets.begin() + depth + 1);
    end.assign(host_offsets.begin() + depth + 1, host_offsets.end());
    if (auto status = scratch.discard(); !status) return std::unexpected(status.error());
  }
  if (begin.back() != ands || end.front() != 0 || end.back() != ands) {
    reset_views();
    return false;
  }
  // Accumulate enough small levels for a single evaluator launch. Holding
  // their slots until the end of the batch is reflected in its live count. A batch ends
  // at the device's evaluator width, so the slots it holds stay bounded by it, and it
  // spans at most `depth` levels.
  DeviceFill fill;
  if (auto status = device_fill(fill); !status) return std::unexpected(status.error());
  const unsigned kEvalBatchWidth = fill.evaluator_roots();
  batches.push_back(0);
  for (unsigned first = 0; first < depth;) {
    unsigned next = first + 1;
    while (next < depth &&
           begin[next] - begin[first] < kEvalBatchWidth && width(next) < kEvalBatchWidth)
      ++next;
    if (end[first] > begin[first])
      return std::unexpected("GPU ALAP slot released before enumeration");
    capacity = std::max(capacity, begin[next] - end[first]);
    batches.push_back(next);
    first = next;
  }
  const auto stride = capacity + 1;  // All PIs share the implicit-cut slot at zero.
  if (auto status = reserve(pool, kCutPlanes * stride + capacity); !status) return std::unexpected(status.error());
  auto* data = pool.data();
  auto* counts = data + (kCutPlanes - 1) * stride;
  free_slots = counts + stride;
  cuts = {data, nullptr, counts, stride};
  if (auto status = check(cudaMemsetAsync(place, 0, g.first_and * sizeof(*place), stream),
                          "initialize ALAP PI slots"); !status) return std::unexpected(status.error());
  init_slot_ring<<<blocks(capacity), kBlockSize, 0, stream>>>(free_slots, capacity, counts);
  if (auto status = check(cudaGetLastError(), "initialize ALAP slot ring"); !status)
    return std::unexpected(status.error());
  return true;
}

Status detail::AlapCuts::prepare_independent(AigView g, cudaStream_t stream) {
  (void)stream;
  reset_views();
  const auto ands = g.node_count - g.first_and;
  if (!ands) return {};
  DeviceFill fill;
  if (auto status = device_fill(fill); !status) return status;
  constexpr auto cut_words = kStoredCutsPerNode * sizeof(LocalCut) / sizeof(std::uint32_t);
  const auto chunk = std::min(ands, fill.resident_threads);
  if (auto status = reserve(pool, std::size_t{chunk} * (cut_words + 1)); !status) return status;
  // One batch per chunk, at most one per AND, so the passes over them end.
  const auto chunks = (ands + chunk - 1) / chunk;
  begin.resize(chunks + 1);
  batches.resize(chunks + 1);
  for (unsigned i = 0; i <= chunks; ++i) {
    begin[i] = i == chunks ? ands : i * chunk;
    batches[i] = i;
  }
  capacity = chunk;
  independent = true;
  first_root = g.first_and;
  cuts = {pool.data(), nullptr, pool.data() + std::size_t{chunk} * cut_words, chunk};
  return {};
}

Status detail::AlapCuts::enumerate(AigView g, AnalysisView a, unsigned first, unsigned next,
                                   cudaStream_t stream) {
  if (independent) {
    const auto roots = begin[next] - begin[first];
    if (!roots) return {};
    // More roots than blocks times warps, so each thread searches its own root.
    const CutArrays arrays{pool.data(), nullptr, const_cast<std::uint32_t*>(cuts.count), roots};
    enumerate_top_down_listed<<<blocks(roots), kBlockSize, 0, stream>>>(
        g, a.fanout, arrays, nullptr, nullptr, root_base(first));
    return check(cudaGetLastError(), "enumerate independent cuts");
  }
  const auto stride = cuts.node_count;
  const CutArrays arrays{pool.data(), nullptr, pool.data() + (kCutPlanes - 1) * stride, stride};
  for (auto layer = first; layer < next;) {
    const auto count = width(layer);
    const CutSlots slots{place, free_slots, begin[layer] % capacity, capacity};
    if (count < kCutWarpWidth) {
      auto stop = layer + 1;
      while (stop < next && width(stop) < kCutWarpWidth) ++stop;
      if (begin[layer] != begin[stop]) {
        enumerate_alap_narrow<<<1, kBlockSize, 0, stream>>>(
            g, a.fanout, arrays, order, device_begin, layer, stop, slots);
      }
      layer = stop;
    } else {
      if (count >= kPairedMinWidth) {
        constexpr auto per_block = kBlockSize / kPairedLanes;
        enumerate_wide<kPairedLanes, true><<<(count + per_block - 1) / per_block, kBlockSize, 0, stream>>>(
            g, a.fanout, arrays, nodes(layer), count, slots);
      } else {
        constexpr auto per_block = kBlockSize / 32;
        enumerate_wide<32, true><<<(count + per_block - 1) / per_block, kBlockSize, 0, stream>>>(
            g, a.fanout, arrays, nodes(layer), count, slots);
      }
      ++layer;
    }
    if (auto status = check(cudaGetLastError(), "enumerate ALAP cuts"); !status) return status;
  }
  return {};
}

Status detail::AlapCuts::release_slots(unsigned first, unsigned next, cudaStream_t stream) {
  if (independent) return {};
  const auto count = end[next] - end[first];
  if (!count || next + 1 == end.size()) return {};
  // The FIFO starts with capacity unused slots. Releases append in expiration
  // order, and the next batch consumes slots in enumeration order.
  recycle_layer<<<blocks(count), kBlockSize, 0, stream>>>(free_slots, capacity,
      end[first] % capacity, expired + end[first], count, place);
  return check(cudaGetLastError(), "recycle ALAP slots");
}

Status detail::AlapCuts::discard() {
  reset_views();
  if (auto status = pool.discard(); !status) return status;
  if (auto status = scratch.discard(); !status) return status;
  if (auto status = winners.discard(); !status) return status;
  return schedule.discard();
}

Status enumerate_cuts(const DeviceAig& g, const DeviceAnalysis& a, DeviceCutSet& out,
                      cudaStream_t stream) {
  const auto graph = g.view();
  if (!graph.node_count || !a.view().node_count || a.revision_ != g.revision_ ||
      g.level_begin_.empty() ||
      (!g.and_by_level_ && graph.node_count > graph.first_and)) {
    return std::unexpected("GPU cuts require analysis of the uploaded graph");
  }
  const std::size_t n = graph.node_count;
  out.view_ = {};
  const auto words = kCutPlanes * n;
  if (auto status = out.storage_.reserve_released(words); !status) return status;
  auto* data = out.storage_.data();
  const CutArrays cuts{data, data + kLeafPlanes * n, data + (kCutPlanes - 1) * n,
                       graph.node_count};
  using detail::blocks;
  using detail::kBlockSize;
  init_cuts<<<blocks(graph.first_and), kBlockSize, 0, stream>>>(cuts, graph.first_and);
  if (auto status = detail::check(cudaGetLastError(), "init_cuts"); !status) return status;
  const auto& begin = g.level_begin_;
  // Keep launch batching for layers too narrow to put many warps on separate blocks.
  for (std::uint32_t first = 0; first + 1 < begin.size();) {
    const auto count = begin[first + 1] - begin[first];
    auto end = first + 1;
    if (count < detail::kCutWarpWidth) {
      while (end + 1 < begin.size() &&
             begin[end + 1] - begin[end] < detail::kCutWarpWidth) ++end;
    }
    if (count >= detail::kCutWarpWidth) {
      const auto* nodes = g.and_by_level_ + begin[first];
      if (count >= kPairedMinWidth) {
        constexpr auto per_block = kBlockSize / 32 * (32 / kPairedLanes);
        enumerate_wide<kPairedLanes><<<(count + per_block - 1) / per_block, kBlockSize, 0, stream>>>(
            graph, a.view().fanout, cuts, nodes, count);
      } else {
        constexpr auto per_block = kBlockSize / 32;
        enumerate_wide<32><<<(count + per_block - 1) / per_block, kBlockSize, 0, stream>>>(
            graph, a.view().fanout, cuts, nodes, count);
      }
    } else if (end == first + 1) {
      enumerate_level<<<blocks(count), kBlockSize, 0, stream>>>(
          graph, a.view().fanout, cuts, g.and_by_level_ + begin[first], count);
    } else {
      enumerate_narrow<<<1, kBlockSize, 0, stream>>>(graph, a.view().fanout, cuts,
          g.and_by_level_, g.device_level_begin_ + first, end - first);
    }
    if (auto status = detail::check(cudaGetLastError(), "enumerate_cuts"); !status) return status;
    first = end;
  }
  out.view_ = {cuts.leaves, cuts.metadata, cuts.count, cuts.n};
  out.revision_ = g.revision_;
  return {};
}

Status enumerate_resident(const DeviceAig& g, const DeviceAnalysis& a, DeviceCutSet& out,
                          cudaStream_t stream, CutSeedPeriod seeds,
                          const std::uint8_t* required) {
  const auto graph = g.view();
  const std::size_t n = graph.node_count;
  if (!n || !a.view().node_count || a.revision_ != g.revision_) {
    return std::unexpected("GPU cuts require analysis of the current graph");
  }
  if (required && seeds != CutSeedPeriod::one && seeds != CutSeedPeriod::four)
    return std::unexpected("GPU cut masks require independent or four-layer seeded cuts");
  out.view_ = {};
  const auto words = kCutPlanes * n + 1;
  if (auto status = out.storage_.reserve_released(words); !status) return status;
  auto* data = out.storage_.data();
  auto* next_tile = data + kCutPlanes * n;
  const CutArrays cuts{data, data + kLeafPlanes * n, data + (kCutPlanes - 1) * n,
                       graph.node_count};
  using detail::blocks;
  using detail::kBlockSize;
  init_resident_cuts<<<blocks(graph.node_count), kBlockSize, 0, stream>>>(cuts, graph.first_and,
                                                                        next_tile, required);
  if (auto status = detail::check(cudaGetLastError(), "init_resident_cuts"); !status) return status;
  if (const auto ands = graph.node_count - graph.first_and; ands) {
    if (seeds == CutSeedPeriod::one) {
      enumerate_top_down<1><<<blocks(ands), kBlockSize, 0, stream>>>(
          graph, a.view().fanout, cuts, a.view().level, required);
    } else if (seeds != CutSeedPeriod::none) {
      switch (seeds) {
        case CutSeedPeriod::four:
          enumerate_top_down<4><<<blocks(ands), kBlockSize, 0, stream>>>(
              graph, a.view().fanout, cuts, a.view().level, required);
          break;
        case CutSeedPeriod::five:
          enumerate_top_down<5><<<blocks(ands), kBlockSize, 0, stream>>>(
              graph, a.view().fanout, cuts, a.view().level, nullptr);
          break;
        case CutSeedPeriod::sixteen:
          enumerate_top_down<16><<<blocks(ands), kBlockSize, 0, stream>>>(
              graph, a.view().fanout, cuts, a.view().level, nullptr);
          break;
        case CutSeedPeriod::one:
        case CutSeedPeriod::none: std::unreachable();
      }
      if (auto status = detail::check(cudaGetLastError(), "seed resident cuts"); !status)
        return status;
      enumerate_seeded_tiles<<<detail::tile_blocks(ands), kBlockSize, 0, stream>>>(
          graph, a.view().fanout, cuts, next_tile);
    } else {
      enumerate_tiles<<<detail::tile_blocks(ands), kBlockSize, 0, stream>>>(
          graph, a.view().fanout, cuts, next_tile);
    }
    if (auto status = detail::check(cudaGetLastError(), "enumerate resident cuts"); !status)
      return status;
  }
  out.view_ = {cuts.leaves, cuts.metadata, cuts.count, cuts.n};
  out.revision_ = g.revision_;
  return {};
}

Status enumerate_listed(AigView graph, const std::uint32_t* fanout, const NodeId* roots,
                        std::uint32_t count, detail::WordBuffer& storage, CutView& out,
                        cudaStream_t stream) {
  out = {};
  if (!count) return {};
  constexpr auto cut_words = kStoredCutsPerNode * sizeof(LocalCut) / sizeof(std::uint32_t);
  if (auto status = storage.reserve_released(std::size_t{count} * (cut_words + 1)); !status)
    return status;
  auto* data = storage.data();
  auto* counts = data + std::size_t{count} * cut_words;
  const CutArrays cuts{data, nullptr, counts, count};
  // A warp per root while every root's warp is resident at once, else a thread per root.
  static std::uint32_t resident_warps = 0;
  if (!resident_warps) {
    int device = 0, processors = 0, threads = 0;
    if (auto status = detail::check(cudaGetDevice(&device), "cudaGetDevice"); !status)
      return status;
    if (auto status = detail::check(
            cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device),
            "cudaDeviceGetAttribute"); !status) return status;
    if (auto status = detail::check(
            cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device),
            "cudaDeviceGetAttribute"); !status) return status;
    resident_warps = static_cast<std::uint32_t>(std::max(1, processors * threads / 32));
  }
  constexpr auto warps = detail::kBlockSize / 32;
  const auto grid = count <= resident_warps ? (count + warps - 1) / warps : detail::blocks(count);
  enumerate_top_down_listed<<<grid, detail::kBlockSize, 0, stream>>>(graph, fanout, cuts, roots);
  if (auto status = detail::check(cudaGetLastError(), "enumerate listed cuts"); !status)
    return status;
  out = {data, nullptr, counts, count};
  return {};
}

Status enumerate_listed_device(AigView graph, const std::uint32_t* fanout, const NodeId* roots,
                               const std::uint32_t* listed, std::uint32_t capacity,
                               std::uint32_t* storage, CutView& out, std::uint32_t grid,
                               cudaStream_t stream) {
  constexpr auto cut_words = kStoredCutsPerNode * sizeof(LocalCut) / sizeof(std::uint32_t);
  auto* counts = storage + std::size_t{capacity} * cut_words;
  const CutArrays cuts{storage, nullptr, counts, capacity};
  enumerate_top_down_listed<<<grid, detail::kBlockSize, 0, stream>>>(graph, fanout, cuts, roots,
                                                                     listed);
  out = {storage, nullptr, counts, capacity};
  return detail::check(cudaGetLastError(), "enumerate listed cuts");
}

std::size_t listed_cut_words(std::uint32_t roots) {
  constexpr auto cut_words = kStoredCutsPerNode * sizeof(LocalCut) / sizeof(std::uint32_t);
  return std::size_t{roots} * (cut_words + 1);
}

Status upload_cuts(const DeviceAig& g, const CutSet& cuts, DeviceCutSet& out,
                   cudaStream_t stream) {
  const auto graph = g.view();
  const std::size_t n = graph.node_count;
  if (n == 0 || cuts.begin.size() != n + 1 || cuts.begin.front() != 0 ||
      cuts.begin.back() != cuts.cuts.size()) {
    return std::unexpected("host cuts do not match the uploaded graph size");
  }

  out.staging_.resize(kCutPlanes * n);
  auto* staging = out.staging_.data();
  const CutArrays arrays{staging, staging + kLeafPlanes * n, staging + (kCutPlanes - 1) * n,
                         graph.node_count};
  for (NodeId node = 0; node < graph.node_count; ++node) {
    const auto first = cuts.begin[node], end = cuts.begin[node + 1];
    if (end <= first || end - first > kMaxCutsPerNode || end > cuts.cuts.size()) {
      return std::unexpected("invalid host cut offsets");
    }
    arrays.count[node] = end - first;
    for (unsigned slot = 0; slot < arrays.count[node]; ++slot) {
      const auto& cut = cuts.cuts[first + slot];
      if (cut.size > kMaxCutLeaves || cut.value > 1001) {
        return std::unexpected("invalid host cut metadata");
      }
      LocalCut packed{{}, pack(cut.size, cut.value, cut.truth)};
      if (slot == 0) {
        const auto expected = trivial(node);
        if (packed.meta != expected.meta || cut.leaves[0] != expected.leaves[0]) {
          return std::unexpected("invalid trivial host cut");
        }
      }
      const NodeId limit = node + (slot == 0);
      NodeId previous = 0;
      for (std::size_t i = 0; i < kMaxCutLeaves; ++i) {
        const NodeId leaf = cut.leaves[i];
        if (i < cut.size ? leaf <= previous || leaf >= limit : leaf != 0) {
          return std::unexpected("invalid host cut leaves");
        }
        packed.leaves[i] = leaf;
        previous = leaf;
      }
      if (slot) arrays.store(node, slot, packed);
    }
  }

  out.view_ = {};
  if (auto status = out.storage_.reserve(out.staging_.size()); !status) return status;
  auto* data = out.storage_.data();
  if (auto status = detail::copy_and_wait(data, out.staging_.data(),
          out.staging_.size() * sizeof(*data), cudaMemcpyHostToDevice, stream); !status) {
    return status;
  }
  out.view_ = {data, data + kLeafPlanes * n, data + (kCutPlanes - 1) * n, graph.node_count};
  out.revision_ = g.revision_;
  return {};
}

Status download(const DeviceCutSet& cuts, CutSet& out, cudaStream_t stream) {
  const auto view = cuts.view();
  const std::size_t n = view.node_count;
  if (!n) return std::unexpected("GPU cuts are unavailable");
  std::vector<std::uint32_t> data(kCutPlanes * n);
  if (auto status = detail::copy_and_wait(data.data(), view.leaves,
          data.size() * sizeof(data[0]), cudaMemcpyDeviceToHost, stream); !status) return status;
  auto* words = data.data();
  const CutArrays arrays{words, words + kLeafPlanes * n, words + (kCutPlanes - 1) * n,
                         view.node_count};
  std::size_t total = 0;
  for (std::size_t node = 0; node < n; ++node) {
    if (arrays.count[node] == 0 || arrays.count[node] > kMaxCutsPerNode) {
      return std::unexpected("invalid device cut count");
    }
    total += arrays.count[node];
  }
  if (total > std::numeric_limits<std::uint32_t>::max()) {
    return std::unexpected("GPU cuts exceed host CutSet offset range");
  }
  out.cuts.resize(total);
  out.begin.resize(n + 1);
  std::uint32_t pos = 0;
  for (NodeId node = 0; node < view.node_count; ++node) {
    out.begin[node] = pos;
    for (unsigned slot = 0; slot < arrays.count[node]; ++slot) {
      auto& cut = out.cuts[pos++];
      const auto packed = arrays.load(node, slot);
      cut.size = static_cast<std::uint8_t>(size_of(packed.meta));
      cut.truth = static_cast<std::uint16_t>(truth_of(packed.meta));
      cut.value = static_cast<std::uint16_t>(value_of(packed.meta));
      for (std::size_t i = 0; i < kMaxCutLeaves; ++i) {
        cut.leaves[i] = packed.leaves[i];
      }
    }
  }
  out.begin[n] = pos;
  return {};
}

}  // namespace aig::gpu
