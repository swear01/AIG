// Checkpoints of published graphs. See "檢查點" in docs/architecture.md.
//
// The versions form a tree whose root is the live (published) graph. Every other version
// stores how to rebuild it from its parent, the neighbour one step closer to the live graph:
// a record that lists the version's nodes in order, each copied from a parent node (its
// fanins mapped back through the copied nodes) or given explicitly, plus the outputs the
// mapping does not predict. The record is bit-packed by blocks of 32 values, so a run of
// nodes copied from consecutive parent nodes costs one bit per node. Naming the live graph
// costs nothing. A commit while versions exist keeps a plain copy of the old live graph, which
// is encoded only once its parent is kept too: a flow publishes many graphs nobody names, and
// a copy passes from one to the next as it is. A restore walks the path to the named version,
// turning every edge it crosses around.
#include "gpu/rewrite.hpp"

#include <algorithm>
#include <bit>
#include <map>

#include <cub/device/device_scan.cuh>
#include <cuda/atomic>

#include "input.cuh"
#include "internal.cuh"

namespace aig::gpu {
namespace detail {

struct Version {
  int parent = -1;
  int children = 0;
  bool copy = false;      // `data` is the graph itself, laid out by graph_in, and no record
  bool keyframe = false;  // the record copies nothing, so it does not read its parent
  bool sorted = false;    // every AND lists its smaller fanin first
  WordBuffer data;
  std::uint32_t explicit_nodes = 0, po_exceptions = 0;
  bool runs = false;       // the sources are given per run instead of per node
  std::uint32_t segments = 0;
  std::uint32_t payload_words[5] = {0, 0, 0, 0, 0};
  std::uint32_t nodes = 0, first_and = 0, pos = 0, depth = 0;
  std::uint64_t checksum = 0;
  std::vector<std::string> names;

  std::size_t bytes() const { return data.bytes(); }
  bool reads_parent() const { return !copy && !keyframe; }
  // Takes the stored record of `other`, built for the same graph.
  void take_record(Version& other) {
    data.swap(other.data);
    copy = other.copy;
    keyframe = other.keyframe;
    sorted = other.sorted;
    std::copy_n(other.payload_words, 5, payload_words);
    runs = other.runs;
    segments = other.segments;
    explicit_nodes = other.explicit_nodes;
    po_exceptions = other.po_exceptions;
    checksum = other.checksum;
  }
};

struct Versions {
  std::vector<std::unique_ptr<Version>> all;  // null entries are free
  std::map<std::string, int> names;
  int root = -1;
  WordBuffer scratch;
  // A restore decodes here, so that the match the decode leaves stays for the record of the
  // edge it turns around.
  WordBuffer decode_scratch;

  int create() {
    for (int i = 0; i < static_cast<int>(all.size()); ++i) {
      if (!all[i]) {
        all[i] = std::make_unique<Version>();
        return i;
      }
    }
    all.push_back(std::make_unique<Version>());
    return static_cast<int>(all.size()) - 1;
  }
  void destroy(int v) { all[v].reset(); }
  int only_child(int v) const {
    for (int i = 0; i < static_cast<int>(all.size()); ++i) {
      if (all[i] && all[i]->parent == v) return i;
    }
    return -1;
  }
};

namespace {

constexpr std::uint32_t kNone = 0xffffffffu;
constexpr std::uint32_t kPending = 0xfefefefeu;  // memset byte 0xfe; never a node ID
constexpr std::uint32_t kExplicit = 0x80000000u;

__device__ __forceinline__ std::uint64_t mix64(std::uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdull;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ull;
  x ^= x >> 33;
  return x;
}

__device__ __forceinline__ std::uint32_t hash_slot(Lit lo, Lit hi, std::uint32_t mask) {
  return static_cast<std::uint32_t>(mix64((std::uint64_t{lo} << 32) | hi)) & mask;
}

__device__ __forceinline__ Lit with_id(std::uint32_t id, Lit sign) { return (id << 1) | (sign & 1u); }

__global__ void insert_ands(AigView b, std::uint32_t* table, std::uint32_t mask) {
  const std::uint64_t k64 = std::uint64_t{b.first_and} + thread_index();
  if (k64 >= b.node_count) return;
  const auto k = static_cast<std::uint32_t>(k64);
  const Lit x = b.fanin0[k], y = b.fanin1[k];
  const Lit lo = min(x, y), hi = max(x, y);
  for (auto h = hash_slot(lo, hi, mask);; h = (h + 1) & mask) {
    const auto prev = atomicCAS(&table[h], kNone, k);
    if (prev == kNone) return;
    const Lit px = b.fanin0[prev], py = b.fanin1[prev];
    if (min(px, py) == lo && max(px, py) == hi) return;  // one of two equal pairs is enough
  }
}

__device__ std::uint32_t find_and(const AigView& b, const std::uint32_t* table,
                                  std::uint32_t mask, Lit lo, Lit hi) {
  for (auto h = hash_slot(lo, hi, mask);; h = (h + 1) & mask) {
    const auto k = table[h];
    if (k == kNone) return kNone;
    const Lit x = b.fanin0[k], y = b.fanin1[k];
    if (min(x, y) == lo && max(x, y) == hi) return k;
  }
}

// The match kernel lets a thread wait for a lower node of its own warp, which needs the
// independent thread scheduling of Volta and later. The value waited for is the only data
// passed this way: a release store pairs with the acquire load here.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#error "checkpoint.cu needs compute capability 7.0 or later"
#endif
__device__ std::uint32_t wait_match(const std::uint32_t* match, std::uint32_t id) {
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device> slot(
      const_cast<std::uint32_t&>(match[id]));
  std::uint32_t value;
  while ((value = slot.load(cuda::memory_order_acquire)) == kPending) __nanosleep(32);
  return value;
}

// Matches every node c of `a` to the node of `b` it can be copied from: the same fanins once
// they are mapped, in the same order. Blocks take node ranges in ticket order and a node
// waits only for lower nodes, so every node it waits for belongs to a block that is already
// running or done. Each node of `b` is claimed by one node of `a` at most.
// Clears *sorted if an AND of `a` has fanin0 > fanin1.
__global__ void check_sorted(AigView a, std::uint32_t* sorted) {
  const std::uint64_t c = std::uint64_t{a.first_and} + thread_index();
  if (c < a.node_count && a.fanin0[c] > a.fanin1[c]) *sorted = 0;
}

// When every AND of `a` lists its smaller fanin first (`sorted`), a node may be copied from
// one whose mapped fanins come in the other order: decoding puts the smaller first again.
__global__ void match_nodes(AigView a, AigView b, const std::uint32_t* table, std::uint32_t mask,
                            std::uint32_t* match, std::uint32_t* inverse, std::uint32_t* ticket,
                            const std::uint32_t* sorted) {
  __shared__ std::uint32_t block;
  if (threadIdx.x == 0) block = atomicAdd(ticket, 1u);
  __syncthreads();
  const std::uint64_t c64 = std::uint64_t{block} * blockDim.x + threadIdx.x;
  if (c64 >= a.node_count) return;
  const auto c = static_cast<std::uint32_t>(c64);
  std::uint32_t found = kNone;
  const Lit l0 = a.fanin0[c], l1 = a.fanin1[c];
  if (c < a.first_and) {
    if (c < b.node_count && l0 == b.fanin0[c] && l1 == b.fanin1[c]) found = c;
  } else if ((l0 >> 1) < c && (l1 >> 1) < c) {
    const auto x0 = wait_match(match, l0 >> 1);
    const auto x1 = wait_match(match, l1 >> 1);
    if (x0 != kNone && x1 != kNone) {
      const Lit n0 = with_id(x0, l0), n1 = with_id(x1, l1);
      const auto k = find_and(b, table, mask, min(n0, n1), max(n0, n1));
      if (k != kNone && ((b.fanin0[k] == n0 && b.fanin1[k] == n1) || *sorted)) found = k;
    }
  }
  if (found != kNone && atomicCAS(&inverse[found], kNone, c) != kNone) found = kNone;
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device>(match[c]).store(
      found, cuda::memory_order_release);
}

// Takes the match a decode left behind: `known` maps every node of `a` that a node of `b`
// was copied from to that node. The copies keep the fanin order when b's record was unsorted
// or `a` is sorted, so each pair is also a match of `a` against `b`.
__global__ void take_known(const std::uint32_t* known, std::uint32_t n, std::uint32_t* match,
                           std::uint32_t* inverse) {
  const auto c = thread_index();
  if (c >= n) return;
  const auto m = known[c];
  match[c] = m;
  if (m != kNone) inverse[m] = c;
}

// `last` is one plus the last copied node up to c, 0 for none (before its max scan).
// A run starts where copying starts or stops, or where the source is not the one after the
// previous node's.
__global__ void classify(const std::uint32_t* match, std::uint32_t n,
                         std::uint32_t* explicit_nodes, std::uint32_t* last,
                         std::uint32_t* run_starts) {
  const auto c = thread_index();
  if (c >= n) return;
  const auto m = match[c];
  explicit_nodes[c] = m == kNone;
  last[c] = m == kNone ? 0u : c + 1;
  bool start = c == 0;
  if (c) {
    const auto p = match[c - 1];
    start = (m == kNone) != (p == kNone) || (m != kNone && m != p + 1);
  }
  run_starts[c] = start;
}

__device__ __forceinline__ std::uint32_t zigzag(std::uint32_t x) {
  return (x << 1) ^ static_cast<std::uint32_t>(static_cast<std::int32_t>(x) >> 31);
}
__device__ __forceinline__ std::uint32_t unzigzag(std::uint32_t x) { return (x >> 1) ^ (0u - (x & 1)); }

// The three columns of a record. Column 0 has one value per node: 0 for an explicit node,
// else one plus the zigzag of how far its source is from the one after the previous copied
// node's source (kNone before the first), so a run of consecutive sources costs one bit per
// node. Columns 1 and 2 hold, per explicit node c, the zigzag of 2c - fanin0 and of
// fanin1 - fanin0.
struct SourceColumn {
  const std::uint32_t* match;
  const std::uint32_t* last;
  __device__ std::uint32_t operator()(std::uint32_t c) const {
    const auto m = match[c];
    if (m == kNone) return 0;
    const auto previous = c ? last[c - 1] : 0u;
    const auto base = previous ? match[previous - 1] : kNone;
    return zigzag(m - base - 1) + 1;
  }
};

// Per run: its length, and the source column at its first node (0 for an explicit run).
struct LengthColumn {
  const std::uint32_t* starts;
  std::uint32_t runs, nodes;
  __device__ std::uint32_t operator()(std::uint32_t r) const {
    return (r + 1 < runs ? starts[r + 1] : nodes) - starts[r];
  }
};

struct JumpColumn {
  SourceColumn source;
  const std::uint32_t* starts;
  __device__ std::uint32_t operator()(std::uint32_t r) const { return source(starts[r]); }
};

struct FaninColumn {
  AigView a;
  const std::uint32_t* list;  // explicit nodes in order
  bool second;
  __device__ std::uint32_t operator()(std::uint32_t e) const {
    const auto c = list[e];
    const Lit f0 = a.fanin0[c];
    return zigzag(second ? a.fanin1[c] - f0 : 2 * c - f0);
  }
};

// Values are packed by blocks of 32, each block in its own bit width, so a block of width w
// takes w words.
template <class Column>
__global__ void column_widths(Column column, std::uint32_t count, std::uint32_t blocks,
                              std::uint32_t* widths) {
  const auto i = thread_index();
  if (i / 32 >= blocks) return;
  auto bits = i < count ? column(i) : 0u;
  for (int offset = 16; offset; offset >>= 1) bits |= __shfl_xor_sync(0xffffffffu, bits, offset);
  if (i % 32 == 0) widths[i / 32] = 32 - __clz(bits);
}

template <class Column>
__global__ void column_write(Column column, std::uint32_t count, std::uint32_t blocks,
                             const std::uint32_t* widths, const std::uint32_t* ends,
                             std::uint8_t* width_bytes, std::uint32_t* payload) {
  const auto i = thread_index();
  const auto b = i / 32;
  if (b >= blocks) return;
  const auto w = widths[b];
  if (i % 32 == 0) width_bytes[b] = static_cast<std::uint8_t>(w);
  if (i >= count || !w) return;
  const auto x = column(i);
  const auto bit = (i % 32) * w;
  const auto word = ends[b] - w + bit / 32, shift = bit % 32;
  atomicOr(&payload[word], x << shift);
  if (shift + w > 32) atomicOr(&payload[word + 1], x >> (32 - shift));
}

struct PackedColumn {
  const std::uint8_t* widths;
  const std::uint32_t* starts;  // first payload word of each block
  const std::uint32_t* payload;
  __device__ std::uint32_t operator[](std::uint32_t i) const {
    const std::uint32_t w = widths[i / 32];
    if (!w) return 0;
    const auto bit = (i % 32) * w;
    const auto word = starts[i / 32] + bit / 32, shift = bit % 32;
    std::uint64_t two = payload[word];
    if (shift + w > 32) two |= std::uint64_t{payload[word + 1]} << 32;
    return static_cast<std::uint32_t>(two >> shift) & (w == 32 ? ~0u : (1u << w) - 1);
  }
};

__global__ void widen(const std::uint8_t* bytes, std::uint32_t count, std::uint32_t* words) {
  const auto i = thread_index();
  if (i < count) words[i] = bytes[i];
}

__device__ __forceinline__ Lit predict_po(const AigView& b, const std::uint32_t* inverse,
                                          std::uint32_t j) {
  if (j >= b.po_count) return kLitInvalid;
  const Lit p = b.pos[j];
  if ((p >> 1) >= b.node_count) return kLitInvalid;
  const auto c = inverse[p >> 1];
  return c == kNone ? kLitInvalid : with_id(c, p);
}

__global__ void po_flags(AigView a, AigView b, const std::uint32_t* inverse,
                         std::uint32_t* flags) {
  const auto j = thread_index();
  if (j >= a.po_count) return;
  flags[j] = predict_po(b, inverse, j) != a.pos[j];
}

// The scans are inclusive: an element is flagged where its count differs from the previous.
__global__ void list_flagged(const std::uint32_t* expl, std::uint32_t n, std::uint32_t* list) {
  const auto c = thread_index();
  if (c >= n) return;
  const auto e = expl[c], pe = c ? expl[c - 1] : 0u;
  if (e != pe) list[pe] = c;
}

__global__ void write_po_exceptions(AigView a, const std::uint32_t* scan, std::uint32_t* index,
                                    Lit* lit) {
  const auto j = thread_index();
  if (j >= a.po_count) return;
  const auto x = scan[j], px = j ? scan[j - 1] : 0u;
  if (x != px) {
    index[px] = j;
    lit[px] = a.pos[j];
  }
}

// Decoding first gives every node its source: the parent node it copies, or kExplicit with
// the index of its explicit fanins. A copied node's source is kNone plus the sum of one plus
// the offsets of the copied nodes up to it.
__global__ void source_steps(PackedColumn column, std::uint32_t n, std::uint32_t* expl,
                             std::uint32_t* step) {
  const auto c = thread_index();
  if (c >= n) return;
  const auto v = column[c];
  expl[c] = v == 0;
  step[c] = v ? 1 + unzigzag(v - 1) : 0u;
}

__global__ void sources(PackedColumn column, std::uint32_t n, const std::uint32_t* expl,
                        std::uint32_t* source) {
  const auto c = thread_index();
  if (c >= n) return;
  source[c] = column[c] == 0 ? (kExplicit | (expl[c] - 1)) : source[c] + kNone;
}

// Runs: lengths and jumps unpacked, then three exclusive scans give each run its first node,
// the sum of the source steps before it, and the explicit nodes before it.
__global__ void run_values(PackedColumn lengths, PackedColumn jumps, std::uint32_t runs,
                           std::uint32_t* first, std::uint32_t* jump, std::uint32_t* step,
                           std::uint32_t* explicit_before) {
  const auto r = thread_index();
  if (r >= runs) return;
  const auto length = lengths[r], j = jumps[r];
  first[r] = length;
  jump[r] = j;
  step[r] = j ? unzigzag(j - 1) + length : 0u;
  explicit_before[r] = j ? 0u : length;
}

__global__ void sources_from_runs(const std::uint32_t* first, const std::uint32_t* jump,
                                  const std::uint32_t* step, const std::uint32_t* explicit_before,
                                  std::uint32_t runs, std::uint32_t n, std::uint32_t* source) {
  const auto c = thread_index();
  if (c >= n) return;
  std::uint32_t lo = 0, hi = runs;
  while (hi - lo > 1) {
    const auto mid = lo + (hi - lo) / 2;
    if (first[mid] <= c) lo = mid;
    else hi = mid;
  }
  const auto offset = c - first[lo];
  const auto j = jump[lo];
  source[c] = j ? step[lo] + unzigzag(j - 1) + offset : (kExplicit | (explicit_before[lo] + offset));
}

__global__ void decode_inverse(const std::uint32_t* source, std::uint32_t n,
                               std::uint32_t* inverse) {
  const auto c = thread_index();
  if (c >= n) return;
  const auto s = source[c];
  if (!(s & kExplicit)) inverse[s] = c;
}

__global__ void decode_nodes(const std::uint32_t* source, PackedColumn first, PackedColumn second,
                             AigView b, std::uint32_t n, std::uint32_t first_and, bool sorted,
                             const std::uint32_t* inverse, Lit* f0, Lit* f1) {
  const auto c = thread_index();
  if (c >= n) return;
  const auto s = source[c];
  if (s & kExplicit) {
    const auto e = s & ~kExplicit;
    const Lit x = 2 * c - unzigzag(first[e]);
    f0[c] = x;
    f1[c] = x + unzigzag(second[e]);
    return;
  }
  const Lit x = b.fanin0[s], y = b.fanin1[s];
  if (c < first_and) {
    f0[c] = x;
    f1[c] = y;
  } else {
    const Lit u = with_id(inverse[x >> 1], x), v = with_id(inverse[y >> 1], y);
    f0[c] = sorted ? min(u, v) : u;
    f1[c] = sorted ? max(u, v) : v;
  }
}

__global__ void decode_pos(AigView b, std::uint32_t count, const std::uint32_t* inverse,
                           Lit* pos) {
  const auto j = thread_index();
  if (j >= count) return;
  pos[j] = predict_po(b, inverse, j);
}

__global__ void apply_po_exceptions(const std::uint32_t* index, const Lit* lit,
                                    std::uint32_t count, Lit* pos) {
  const auto x = thread_index();
  if (x >= count) return;
  pos[index[x]] = lit[x];
}

__global__ void checksum_kernel(AigView g, unsigned long long* out) {
  std::uint64_t local = 0;
  const std::uint64_t total = std::uint64_t{g.node_count} + g.po_count;
  for (std::uint64_t i = thread_index(); i < total; i += std::uint64_t{gridDim.x} * blockDim.x) {
    if (i < g.node_count) {
      local += mix64((i << 1) ^ mix64((std::uint64_t{g.fanin0[i]} << 32) | g.fanin1[i]));
    } else {
      local += mix64((((i - g.node_count) << 1) | 1) ^ mix64(g.pos[i - g.node_count] + 0x9e37ull));
    }
  }
  for (int offset = 16; offset; offset >>= 1) local += __shfl_down_sync(0xffffffffu, local, offset);
  if ((threadIdx.x & 31) == 0) atomicAdd(out, static_cast<unsigned long long>(local));
}

struct MaxOp {
  __device__ std::uint32_t operator()(std::uint32_t a, std::uint32_t b) const { return a > b ? a : b; }
};

std::uint32_t grid(std::uint64_t count) {
  return static_cast<std::uint32_t>((count + kBlockSize - 1) / kBlockSize);
}

Status launched(const char* what) { return check(cudaGetLastError(), what); }

// Layout of a graph in one buffer: fanin0, fanin1, outputs, then the words an uploaded input
// keeps after them, so the buffer can serve as a graph slot.
AigView graph_in(WordBuffer& buffer, std::uint32_t nodes, std::uint32_t first_and,
                 std::uint32_t pos) {
  auto* data = buffer.data();
  return {data, data + nodes, data + 2 * std::size_t{nodes}, nodes, first_and, pos};
}

Status reserve_graph(WordBuffer& buffer, std::uint32_t nodes, std::uint32_t pos) {
  return buffer.reserve_released(input_words(nodes, pos));
}

std::uint32_t column_blocks(std::uint32_t count) { return (count + 31) / 32; }
std::size_t width_words(std::uint32_t count) { return (column_blocks(count) + 3) / 4; }

// Where the parts of a record start: per column its block widths (bytes) and payload, then
// the output exceptions.
constexpr int kColumns = 5;  // sources per node; run lengths, run jumps; fanin0, fanin1

struct RecordLayout {
  std::uint8_t* widths[kColumns];
  std::uint32_t* payload[kColumns];
  std::uint32_t* po_index;
  Lit* po_lit;
  std::size_t words;
};

std::size_t record_words(const std::uint32_t counts[kColumns],
                         const std::uint32_t payload_words[kColumns], std::uint32_t po_exceptions) {
  std::size_t words = 2 * std::size_t{po_exceptions};
  for (int k = 0; k < kColumns; ++k) words += width_words(counts[k]) + payload_words[k];
  return words;
}

RecordLayout layout(std::uint32_t* data, const std::uint32_t counts[kColumns],
                    const std::uint32_t payload_words[kColumns], std::uint32_t po_exceptions) {
  RecordLayout at{};
  std::size_t offset = 0;
  for (int k = 0; k < kColumns; ++k) {
    at.widths[k] = reinterpret_cast<std::uint8_t*>(data + offset);
    offset += width_words(counts[k]);
    at.payload[k] = data + offset;
    offset += payload_words[k];
  }
  at.po_index = data + offset;
  at.po_lit = at.po_index + po_exceptions;
  at.words = offset + 2 * std::size_t{po_exceptions};
  return at;
}

Status scan_sum(void* temp, std::size_t bytes, std::uint32_t* data, std::size_t n,
                const char* what) {
  return check(cub::DeviceScan::InclusiveSum(temp, bytes, data, data, n), what);
}

Status scan_bytes(std::size_t n, std::size_t& bytes) {
  std::size_t sum = 0, max = 0;
  auto* none = static_cast<std::uint32_t*>(nullptr);
  if (auto status = check(cub::DeviceScan::InclusiveSum(nullptr, sum, none, none, n),
                          "size checkpoint scan"); !status) return status;
  if (auto status = check(cub::DeviceScan::InclusiveScan(nullptr, max, none, none, MaxOp{}, n),
                          "size checkpoint scan"); !status) return status;
  bytes = std::max(sum, max);
  return {};
}

}  // namespace

Status checksum(AigView g, WordBuffer& scratch, std::uint64_t& out) {
  if (auto status = scratch.reserve(2); !status) return status;
  auto* sum = reinterpret_cast<unsigned long long*>(scratch.data());
  if (auto status = check(cudaMemsetAsync(sum, 0, sizeof(*sum)), "clear checksum"); !status)
    return status;
  const std::uint64_t total = std::uint64_t{g.node_count} + g.po_count;
  const auto blocks_needed = std::max<std::uint32_t>(1, std::min<std::uint64_t>(grid(total), 4096));
  checksum_kernel<<<blocks_needed, kBlockSize>>>(g, sum);
  if (auto status = launched("checkpoint checksum"); !status) return status;
  return copy_and_wait(&out, sum, sizeof(out), cudaMemcpyDeviceToHost, nullptr);
}

// Fills `out` with the record that rebuilds `a` from `b`, and the shape of `a`. The sources
// are stored per node or per run, whichever packs smaller.
Status build_record_queued(AigView a, std::uint32_t depth, AigView b, Version& out,
                           WordBuffer& scratch, const std::uint32_t* known, bool b_sorted) {
  out.nodes = a.node_count;
  out.first_and = a.first_and;
  out.pos = a.po_count;
  out.depth = depth;
  if (auto status = checksum(a, scratch, out.checksum); !status) return status;

  const std::size_t ands = b.node_count - b.first_and;
  // With a known match there is nothing to hash.
  const std::size_t table = known ? 0 : std::bit_ceil(std::max<std::size_t>(2 * ands, 2));
  const std::size_t n = std::max<std::uint32_t>(a.node_count, 1);
  const std::size_t pos = std::max<std::uint32_t>(a.po_count, 1);
  const std::size_t blocks = column_blocks(static_cast<std::uint32_t>(n));
  std::size_t temp_bytes = 0;
  if (auto status = scan_bytes(std::max(n, pos), temp_bytes); !status) return status;
  // The hash table is needed only while matching; the block ends of the columns and their
  // scans reuse it.
  const std::size_t front = std::max(table, 2 * kColumns * blocks);
  // front, match, inverse, explicit scan, last copied node, run scan, explicit list, run list,
  // output scan, ticket, cub
  const std::size_t words = front + 6 * n + b.node_count + pos + 4 + (temp_bytes + 3) / 4 + 1;
  if (auto status = scratch.reserve_released(words); !status) return status;
  auto* hash = scratch.data();
  auto* match = hash + front;
  auto* inverse = match + n;
  auto* expl = inverse + b.node_count;
  auto* last = expl + n;
  auto* run_scan = last + n;
  auto* list = run_scan + n;
  auto* run_list = list + n;
  auto* po_scan = run_list + n;
  auto* ticket = po_scan + pos;
  auto* sorted = ticket + 1;
  auto* temp = ticket + 4;
  const auto mask = static_cast<std::uint32_t>(table - 1);
  const auto memset = [](void* p, int value, std::size_t bytes) {
    return check(cudaMemsetAsync(p, value, bytes), "clear checkpoint scratch");
  };
  if (auto status = memset(inverse, 0xff, std::size_t{b.node_count} * 4); !status) return status;
  if (auto status = memset(ticket, 0, 4); !status) return status;
  if (auto status = memset(sorted, 0xff, 4); !status) return status;
  if (known && a.first_and == b.first_and && a.node_count > a.first_and && b_sorted) {
    // b's copies list the smaller fanin first; they match `a` only if `a` does too.
    check_sorted<<<grid(a.node_count - a.first_and), kBlockSize>>>(a, sorted);
    if (auto status = launched("checkpoint order"); !status) return status;
    std::uint32_t a_sorted = 0;
    if (auto status = copy_and_wait(&a_sorted, sorted, 4, cudaMemcpyDeviceToHost, nullptr);
        !status) return status;
    if (!a_sorted) return build_record_queued(a, depth, b, out, scratch, nullptr, false);
  }
  if (known && a.first_and == b.first_and) {
    if (a.node_count) {
      take_known<<<grid(a.node_count), kBlockSize>>>(known, a.node_count, match, inverse);
      if (auto status = launched("checkpoint known match"); !status) return status;
    }
    if (a.node_count > a.first_and && !b_sorted) {
      check_sorted<<<grid(a.node_count - a.first_and), kBlockSize>>>(a, sorted);
      if (auto status = launched("checkpoint order"); !status) return status;
    }
  } else if (a.first_and == b.first_and) {
    if (auto status = memset(hash, 0xff, table * 4); !status) return status;
    if (auto status = memset(match, 0xfe, n * 4); !status) return status;
    if (a.node_count > a.first_and) {
      check_sorted<<<grid(a.node_count - a.first_and), kBlockSize>>>(a, sorted);
      if (auto status = launched("checkpoint order"); !status) return status;
    }
    if (ands) {
      insert_ands<<<grid(ands), kBlockSize>>>(b, hash, mask);
      if (auto status = launched("checkpoint hash"); !status) return status;
    }
    if (a.node_count) {
      match_nodes<<<grid(a.node_count), kBlockSize>>>(a, b, hash, mask, match, inverse, ticket,
                                                      sorted);
      if (auto status = launched("checkpoint match"); !status) return status;
    }
  } else if (auto status = memset(match, 0xff, n * 4); !status) {
    // Different inputs: every node is explicit.
    return status;
  }
  if (a.node_count) {
    classify<<<grid(a.node_count), kBlockSize>>>(match, a.node_count, expl, last, run_scan);
    if (auto status = launched("checkpoint classify"); !status) return status;
    if (auto status = scan_sum(temp, temp_bytes, expl, a.node_count, "scan explicit nodes");
        !status) return status;
    if (auto status = scan_sum(temp, temp_bytes, run_scan, a.node_count, "scan runs"); !status)
      return status;
    if (auto status = check(cub::DeviceScan::InclusiveScan(temp, temp_bytes, last, last, MaxOp{},
                                                           a.node_count), "scan copied nodes");
        !status) return status;
    list_flagged<<<grid(a.node_count), kBlockSize>>>(expl, a.node_count, list);
    if (auto status = launched("list explicit nodes"); !status) return status;
    list_flagged<<<grid(a.node_count), kBlockSize>>>(run_scan, a.node_count, run_list);
    if (auto status = launched("list runs"); !status) return status;
  }
  if (a.po_count) {
    po_flags<<<grid(a.po_count), kBlockSize>>>(a, b, inverse, po_scan);
    if (auto status = launched("checkpoint outputs"); !status) return status;
    if (auto status = scan_sum(temp, temp_bytes, po_scan, a.po_count, "scan outputs"); !status)
      return status;
  }
  // explicit nodes, runs, output exceptions, sorted
  std::uint32_t totals[4] = {0, 0, 0, 0};
  const auto read = [](std::uint32_t& to, const std::uint32_t* from) {
    return check(cudaMemcpyAsync(&to, from, 4, cudaMemcpyDeviceToHost), "read checkpoint totals");
  };
  // Every queued read lands in `totals` before this returns, even when a later one fails.
  Status reads = Status{};
  const auto queue = [&](std::uint32_t& to, const std::uint32_t* from) {
    if (reads) static_cast<void>(reads = read(to, from));
  };
  if (a.node_count) {
    queue(totals[0], expl + a.node_count - 1);
    queue(totals[1], run_scan + a.node_count - 1);
  }
  if (a.po_count) queue(totals[2], po_scan + a.po_count - 1);
  queue(totals[3], sorted);
  const auto synced = check(cudaStreamSynchronize(nullptr), "read checkpoint totals");
  if (!reads) return reads;
  if (!synced) return synced;

  // Block widths of every column, then their scans into the end word of each block.
  const SourceColumn source{match, last};
  const LengthColumn length{run_list, totals[1], a.node_count};
  const JumpColumn jump{source, run_list};
  const FaninColumn first{a, list, false}, second{a, list, true};
  std::uint32_t counts[kColumns] = {a.node_count, totals[1], totals[1], totals[0], totals[0]};
  std::uint32_t* ends[kColumns];
  std::uint32_t* scanned[kColumns];
  std::size_t all_blocks = 0;
  for (int k = 0; k < kColumns; ++k) {
    ends[k] = hash + all_blocks;
    all_blocks += column_blocks(counts[k]);
  }
  for (int k = 0; k < kColumns; ++k) scanned[k] = ends[k] + all_blocks;
  // Launches `kernel` with the column functor of column k.
  const auto with_column = [&](int k, auto launch) {
    switch (k) {
      case 0: launch(source); break;
      case 1: launch(length); break;
      case 2: launch(jump); break;
      case 3: launch(first); break;
      default: launch(second); break;
    }
  };
  std::uint32_t payload_words[kColumns] = {};
  const auto measure = [&]() -> Status {
    for (int k = 0; k < kColumns; ++k) {
      const auto blocks_k = column_blocks(counts[k]);
      if (!blocks_k) continue;
      with_column(k, [&](auto column) {
        column_widths<<<grid(std::uint64_t{blocks_k} * 32), kBlockSize>>>(column, counts[k],
                                                                           blocks_k, ends[k]);
      });
      if (auto status = launched("measure checkpoint column"); !status) return status;
      if (auto status = check(cub::DeviceScan::InclusiveSum(temp, temp_bytes, ends[k],
                                                            scanned[k], blocks_k),
                              "scan checkpoint column");
          !status)
        return status;
      if (auto status = read(payload_words[k], scanned[k] + blocks_k - 1); !status) return status;
    }
    return {};
  };
  // As with `totals`, queued reads land in `payload_words` before any return.
  const auto measured = measure();
  const auto measure_synced = check(cudaStreamSynchronize(nullptr), "read checkpoint column");
  if (!measured) return measured;
  if (!measure_synced) return measure_synced;
  const auto column_size = [&](int k) { return width_words(counts[k]) + payload_words[k]; };
  out.runs = column_size(1) + column_size(2) < column_size(0);
  if (out.runs) counts[0] = payload_words[0] = 0;
  else counts[1] = counts[2] = payload_words[1] = payload_words[2] = 0;

  out.explicit_nodes = totals[0];
  out.segments = out.runs ? totals[1] : 0;
  out.po_exceptions = totals[2];
  out.sorted = totals[3] != 0;
  out.keyframe = out.explicit_nodes == out.nodes && out.po_exceptions == out.pos;
  std::copy_n(payload_words, kColumns, out.payload_words);
  const auto size = std::max<std::size_t>(record_words(counts, payload_words, totals[2]), 1);
  if (auto status = out.data.discard(); !status) return status;
  if (auto status = out.data.reserve(size); !status) return status;
  if (auto status = memset(out.data.data(), 0, size * 4); !status) return status;
  const auto at = layout(out.data.data(), counts, payload_words, totals[2]);
  for (int k = 0; k < kColumns; ++k) {
    const auto blocks_k = column_blocks(counts[k]);
    if (!blocks_k) continue;
    with_column(k, [&](auto column) {
      column_write<<<grid(std::uint64_t{blocks_k} * 32), kBlockSize>>>(
          column, counts[k], blocks_k, ends[k], scanned[k], at.widths[k], at.payload[k]);
    });
    if (auto status = launched("write checkpoint column"); !status) return status;
  }
  if (out.po_exceptions) {
    write_po_exceptions<<<grid(a.po_count), kBlockSize>>>(a, po_scan, at.po_index, at.po_lit);
    if (auto status = launched("write checkpoint outputs"); !status) return status;
  }
  return check(cudaStreamSynchronize(nullptr), "write checkpoint");
}

// Rebuilds version `v` from its parent `b` into `out`, laid out by graph_in.
// A failed build drains the stream before its buffers can be freed or reused.
// `known`, when given, is the match of a decode of `b` from `a` (decode_matched), which
// replaces hashing `b`; `b_sorted` is whether that record was sorted.
Status build_record(AigView a, std::uint32_t depth, AigView b, Version& out,
                    WordBuffer& scratch, const std::uint32_t* known = nullptr,
                    bool b_sorted = false) {
  auto status = build_record_queued(a, depth, b, out, scratch, known, b_sorted);
  if (!status) static_cast<void>(cudaStreamSynchronize(nullptr));
  return status;
}

// Lays out a copy of `g` in `out`.
Status copy_graph(AigView g, WordBuffer& out) {
  if (auto status = reserve_graph(out, g.node_count, g.po_count); !status) return status;
  const auto to = graph_in(out, g.node_count, g.first_and, g.po_count);
  const auto copy = [](const Lit* dst, const Lit* src, std::uint32_t words) {
    return check(cudaMemcpyAsync(const_cast<Lit*>(dst), src, std::size_t{words} * sizeof(Lit),
                                 cudaMemcpyDeviceToDevice), "copy checkpoint");
  };
  auto status = copy(to.fanin0, g.fanin0, g.node_count);
  if (status) static_cast<void>(status = copy(to.fanin1, g.fanin1, g.node_count));
  if (status) static_cast<void>(status = copy(to.pos, g.pos, g.po_count));
  const auto synced = check(cudaStreamSynchronize(nullptr), "copy checkpoint");
  return status ? synced : status;
}

// Fills `out` with a copy of `g`, and its shape.
Status build_copy(AigView g, std::uint32_t depth, Version& out) {
  out.copy = true;
  out.nodes = g.node_count;
  out.first_and = g.first_and;
  out.pos = g.po_count;
  out.depth = depth;
  return copy_graph(g, out.data);
}

Status decode(const Version& v, AigView b, WordBuffer& out, AigView& view, WordBuffer& scratch) {
  if (auto status = reserve_graph(out, v.nodes, v.pos); !status) return status;
  view = graph_in(out, v.nodes, v.first_and, v.pos);
  auto* f0 = const_cast<Lit*>(view.fanin0);
  auto* f1 = const_cast<Lit*>(view.fanin1);
  auto* pos = const_cast<Lit*>(view.pos);
  auto* data = const_cast<WordBuffer&>(v.data).data();
  const std::uint32_t counts[kColumns] = {v.runs ? 0 : v.nodes, v.segments, v.segments,
                                          v.explicit_nodes, v.explicit_nodes};
  const auto at = layout(data, counts, v.payload_words, v.po_exceptions);
  const std::size_t n = std::max<std::uint32_t>(v.nodes, 1);
  std::size_t all_blocks = 0;
  for (auto count : counts) all_blocks += column_blocks(count);
  // A record that copies nothing does not read its parent.
  const std::uint32_t parent_nodes = v.keyframe ? 0 : b.node_count;
  const std::size_t runs = v.segments;
  std::size_t temp_bytes = 0;
  if (auto status = scan_bytes(std::max({n, all_blocks, runs}), temp_bytes); !status) return status;
  // inverse, sources, explicit scan, block starts, four arrays per run, cub
  const std::size_t words = std::size_t{parent_nodes} + 2 * n + all_blocks + 4 * runs + 1 +
                            (temp_bytes + 3) / 4 + 1;
  if (auto status = scratch.reserve_released(words); !status) return status;
  auto* inverse = scratch.data();
  auto* source = inverse + parent_nodes;
  auto* expl = source + n;
  auto* starts = expl + n;
  auto* run_first = starts + all_blocks;
  auto* run_jump = run_first + runs;
  auto* run_step = run_jump + runs;
  auto* run_explicit = run_step + runs;
  auto* temp = run_explicit + runs + 1;
  if (auto status = check(cudaMemsetAsync(inverse, 0xff, std::size_t{parent_nodes} * 4),
                          "clear checkpoint inverse"); !status) return status;
  PackedColumn columns[kColumns];
  for (std::size_t k = 0, offset = 0; k < kColumns; offset += column_blocks(counts[k]), ++k) {
    const auto blocks_k = column_blocks(counts[k]);
    columns[k] = {at.widths[k], starts + offset, at.payload[k]};
    if (!blocks_k) continue;
    widen<<<grid(blocks_k), kBlockSize>>>(at.widths[k], blocks_k, starts + offset);
    if (auto status = launched("restore checkpoint column"); !status) return status;
    if (auto status = check(cub::DeviceScan::ExclusiveSum(temp, temp_bytes, starts + offset,
                                                          starts + offset, blocks_k),
                            "scan checkpoint column"); !status) return status;
  }
  const auto exclusive = [&](std::uint32_t* data_k, std::size_t count) {
    return check(cub::DeviceScan::ExclusiveSum(temp, temp_bytes, data_k, data_k, count),
                 "scan checkpoint runs");
  };
  if (v.nodes && v.runs) {
    run_values<<<grid(runs), kBlockSize>>>(columns[1], columns[2], v.segments, run_first, run_jump,
                                           run_step, run_explicit);
    if (auto status = launched("restore checkpoint runs"); !status) return status;
    for (auto* array : {run_first, run_step, run_explicit}) {
      if (auto status = exclusive(array, runs); !status) return status;
    }
    sources_from_runs<<<grid(v.nodes), kBlockSize>>>(run_first, run_jump, run_step, run_explicit,
                                                     v.segments, v.nodes, source);
    if (auto status = launched("restore checkpoint sources"); !status) return status;
  } else if (v.nodes) {
    source_steps<<<grid(v.nodes), kBlockSize>>>(columns[0], v.nodes, expl, source);
    if (auto status = launched("restore checkpoint sources"); !status) return status;
    if (auto status = scan_sum(temp, temp_bytes, expl, v.nodes, "scan explicit nodes"); !status)
      return status;
    if (auto status = scan_sum(temp, temp_bytes, source, v.nodes, "scan sources"); !status)
      return status;
    sources<<<grid(v.nodes), kBlockSize>>>(columns[0], v.nodes, expl, source);
    if (auto status = launched("restore checkpoint sources"); !status) return status;
  }
  if (v.nodes) {
    if (parent_nodes) {
      decode_inverse<<<grid(v.nodes), kBlockSize>>>(source, v.nodes, inverse);
      if (auto status = launched("restore checkpoint map"); !status) return status;
    }
    decode_nodes<<<grid(v.nodes), kBlockSize>>>(source, columns[3], columns[4], b, v.nodes,
                                                v.first_and, v.sorted, inverse, f0, f1);
    if (auto status = launched("restore checkpoint nodes"); !status) return status;
  }
  if (v.pos && parent_nodes) {
    decode_pos<<<grid(v.pos), kBlockSize>>>(b, v.pos, inverse, pos);
    if (auto status = launched("restore checkpoint outputs"); !status) return status;
  }
  if (v.po_exceptions) {
    apply_po_exceptions<<<grid(v.po_exceptions), kBlockSize>>>(at.po_index, at.po_lit,
                                                               v.po_exceptions, pos);
    if (auto status = launched("restore checkpoint outputs"); !status) return status;
  }
  return {};
}

// Decodes and checks the result against the checksum taken when the record was built. The
// check uses `check_scratch`, so `scratch` keeps what the decode left: for a record that is
// not a keyframe, its first b.node_count words map each node of `b` to the node copied from
// it, kNone for none.
Status decode_checked(const Version& v, AigView b, WordBuffer& out, AigView& view,
                      WordBuffer& scratch, WordBuffer* check_scratch = nullptr) {
  if (v.copy) {
    const auto from = graph_in(const_cast<WordBuffer&>(v.data), v.nodes, v.first_and, v.pos);
    if (auto status = copy_graph(from, out); !status) return status;
    view = graph_in(out, v.nodes, v.first_and, v.pos);
    return {};
  }
  if (auto status = decode(v, b, out, view, scratch); !status) {
    static_cast<void>(cudaStreamSynchronize(nullptr));
    return status;
  }
  std::uint64_t sum = 0;
  if (auto status = checksum(view, check_scratch ? *check_scratch : scratch, sum); !status)
    return status;
  if (sum != v.checksum) return std::unexpected("checkpoint does not rebuild its graph");
  return {};
}

}  // namespace detail

namespace {

using detail::Version;
using detail::Versions;

std::unexpected<Error> failed(const Status& status) {
  return std::unexpected(Error{ErrorCode::kUnsupported, status.error()});
}

std::unexpected<Error> unknown(const std::string& name) {
  return std::unexpected(Error{ErrorCode::kInvalidGraph, "no checkpoint named '" + name + "'"});
}

}  // namespace

void RewriteEngine::VersionsDeleter::operator()(detail::Versions* versions) const {
  delete versions;
}

void RewriteEngine::reset() {
  published_ = -1;
  versions_.reset();
}

Result<Snapshot> RewriteEngine::adopt(const Aig& input) {
  return tracked([&]() -> Result<Snapshot> {
    int slot = 0;
    while (slot == published_) ++slot;
    if (auto uploaded = upload_input(input, slot); !uploaded) return std::unexpected(uploaded.error());
    if (auto status = analyze_current(graphs_[slot]); !status) {
      drop_input(slot);
      return failed(status);
    }
    if (auto admitted = admit_analyzed_input(slot, ~0u); !admitted)
      return std::unexpected(admitted.error());
    published_ = slot;
    const auto view = graphs_[slot].view();
    return Snapshot{view.node_count - view.first_and, graphs_[slot].depth()};
  });
}

Result<void> RewriteEngine::checkpoint(const std::string& name) {
  if (published_ < 0) return std::unexpected(Error{ErrorCode::kInvalidGraph, "no AIG loaded"});
  // The empty name pins a version during a restore.
  if (name.empty()) return std::unexpected(Error{ErrorCode::kInvalidGraph, "empty checkpoint name"});
  if (!versions_) versions_.reset(new Versions);
  auto& vs = *versions_;
  if (vs.root < 0) {
    vs.root = vs.create();
    auto& root = *vs.all[vs.root];
    const auto& graph = graphs_[published_];
    root.nodes = graph.view().node_count;
    root.first_and = graph.view().first_and;
    root.pos = graph.view().po_count;
    root.depth = graph.depth();
  }
  if (auto it = vs.names.find(name); it != vs.names.end()) {
    if (it->second == vs.root) return {};
    const int old = it->second;
    std::erase(vs.all[old]->names, name);
    vs.all[vs.root]->names.push_back(name);
    it->second = vs.root;
    prune(old);
    return {};
  }
  vs.all[vs.root]->names.push_back(name);
  vs.names.emplace(name, vs.root);
  return {};
}

Result<void> RewriteEngine::discard(const std::string& name) {
  if (!versions_) return unknown(name);
  auto& vs = *versions_;
  const auto it = vs.names.find(name);
  if (it == vs.names.end()) return unknown(name);
  const int v = it->second;
  vs.names.erase(it);
  std::erase(vs.all[v]->names, name);
  prune(v);
  return {};
}

// Drops versions nothing names or needs, starting at `v`. A version with one child is spliced
// out by storing the child relative to the grandparent; if that fails the version stays.
void RewriteEngine::prune(int v) {
  auto& vs = *versions_;
  while (v >= 0) {
    auto& version = *vs.all[v];
    if (!version.names.empty()) return;
    if (v == vs.root) {
      if (version.children == 0) {
        vs.destroy(v);
        vs.root = -1;
        static_cast<void>(vs.scratch.discard());
      }
      return;
    }
    if (version.children == 0) {
      const int parent = version.parent;
      vs.destroy(v);
      --vs.all[parent]->children;
      v = parent;
      continue;
    }
    if (version.children == 1) static_cast<void>(splice(v));
    return;
  }
}

Status RewriteEngine::materialize(int v, detail::WordBuffer& out, AigView& view) {
  auto& vs = *versions_;
  std::vector<int> path;
  for (int w = v; w != vs.root; w = vs.all[w]->parent) path.push_back(w);
  detail::WordBuffer ping, pong;
  AigView current = graphs_[published_].view();
  for (std::size_t i = path.size(); i-- > 0;) {
    auto& target = i == 0 ? out : (i % 2 ? ping : pong);
    AigView next;
    if (auto status = detail::decode_checked(*vs.all[path[i]], current, target, next, vs.scratch);
        !status) return status;
    current = next;
  }
  view = current;
  return {};
}

Status RewriteEngine::splice(int v) {
  auto& vs = *versions_;
  const int child = vs.only_child(v);
  const int parent = vs.all[v]->parent;
  auto& next = *vs.all[child];
  if (next.reads_parent()) {
    detail::WordBuffer parent_graph, middle, child_graph;
    AigView p = graphs_[published_].view(), m, c;
    if (parent != vs.root) {
      if (auto status = materialize(parent, parent_graph, p); !status) return status;
    }
    if (auto status = detail::decode_checked(*vs.all[v], p, middle, m, vs.scratch); !status)
      return status;
    if (auto status = detail::decode_checked(next, m, child_graph, c, vs.scratch); !status)
      return status;
    Version record;
    if (auto status = detail::build_record(c, next.depth, p, record, vs.scratch); !status)
      return status;
    next.take_record(record);
  }
  next.parent = parent;
  vs.destroy(v);
  static_cast<void>(vs.scratch.discard());
  return {};
}

// Turns the copies among the children of `v`, which is about to be stored, into records
// relative to it. `graph` is the graph of `v`. A copy that cannot be encoded stays one.
void RewriteEngine::encode_children(int v, const AigView& graph, int except) {
  auto& vs = *versions_;
  for (int c = 0; c < static_cast<int>(vs.all.size()); ++c) {
    if (c == except || !vs.all[c] || vs.all[c]->parent != v || !vs.all[c]->copy) continue;
    auto& child = *vs.all[c];
    const auto view = detail::graph_in(child.data, child.nodes, child.first_and, child.pos);
    Version record;
    if (detail::build_record(view, child.depth, graph, record, vs.scratch)) child.take_record(record);
  }
}

Result<void> RewriteEngine::track_commit(int slot, std::uint64_t revision) {
  if (!versions_ || versions_->root < 0) return {};
  if (published_ == slot && graphs_[slot].revision_ == revision) return {};
  auto& vs = *versions_;
  const auto drop_all = [&](std::string why) -> Result<void> {
    versions_.reset();
    return std::unexpected(Error{ErrorCode::kUnsupported, "checkpoints were dropped: " + why});
  };
  if (slot < 0 || published_ == slot) return drop_all("the previous graph was edited in place");

  const auto old_view = graphs_[slot].view();
  const auto& live = graphs_[published_];
  const auto live_view = live.view();
  const int root = vs.root;
  auto& old_root = *vs.all[root];
  // What the old root turns into: a copy, or nothing. Its only child then moves to the new
  // live graph, for which a record relative to the old root turns into a copy too.
  const bool keep = !old_root.names.empty() || old_root.children >= 2;
  const int child = !keep && old_root.children == 1 ? vs.only_child(root) : -1;
  Version stored;
  const auto build = [&]() -> Status {
    if (keep) return detail::build_copy(old_view, old_root.depth, stored);
    if (child < 0 || !vs.all[child]->reads_parent()) return {};
    const auto& moved = *vs.all[child];
    AigView view;
    if (auto status = detail::decode_checked(moved, old_view, stored.data, view, vs.scratch);
        !status) return status;
    stored.copy = true;
    return {};
  };
  auto built = build();
  if (!built && recover_device_memory(Error{ErrorCode::kUnsupported, built.error()}, slot))
    static_cast<void>(built = build());
  if (built && keep) encode_children(root, old_view);
  static_cast<void>(vs.scratch.discard());
  if (!built) {
    // The pass is undone so that every checkpoint stays reachable.
    published_ = slot;
    return std::unexpected(Error{ErrorCode::kUnsupported,
                                 "cannot store the previous graph for its checkpoints: " +
                                     built.error()});
  }

  const int next_root = vs.create();
  auto& next = *vs.all[next_root];
  next.nodes = live_view.node_count;
  next.first_and = live_view.first_and;
  next.pos = live_view.po_count;
  next.depth = live.depth();
  if (keep) {
    old_root.take_record(stored);
    old_root.parent = next_root;
    next.children = 1;
  } else if (child >= 0) {
    auto& moved = *vs.all[child];
    if (moved.reads_parent()) moved.take_record(stored);
    moved.parent = next_root;
    next.children = 1;
    vs.destroy(root);
  } else {
    vs.destroy(root);
    vs.destroy(next_root);
    vs.root = -1;
    return {};
  }
  vs.root = next_root;
  return {};
}

// Publishes `child`, a child of the root, and stores the old root if anything still needs it.
Result<void> RewriteEngine::reroot_child(int child) {
  auto& vs = *versions_;
  const int root = vs.root;
  auto& old_root = *vs.all[root];
  auto& next = *vs.all[child];
  int slot = 0;
  while (slot == published_) ++slot;
  // Prefer a free slot that already holds enough words.
  for (int s = 0; s < static_cast<int>(graphs_.size()); ++s) {
    if (s != published_ && graphs_[s].storage_.bytes() >= graphs_[slot].storage_.bytes()) slot = s;
  }
  if (restore_fault_ >= 0 && restore_fault_-- == 0)
    return std::unexpected(Error{ErrorCode::kUnsupported, "injected restore failure"});
  auto& graph = graphs_[slot];
  const auto old_view = graphs_[published_].view();
  const bool keep = !old_root.names.empty() || old_root.children >= 2;
  Version record;
  AigView view;
  const auto build = [&]() -> Status {
    graph.set_resident({}, 0);
    if (next.copy) {
      view = detail::graph_in(next.data, next.nodes, next.first_and, next.pos);
    } else if (auto status = detail::decode_checked(next, old_view, graph.storage_, view,
                                                    vs.decode_scratch, &vs.scratch);
               !status) {
      return status;
    }
    if (!keep) return {};
    // Without a match to reuse, a copy leaves the encoding to when it is needed.
    if (!next.reads_parent()) return detail::build_copy(old_view, old_root.depth, record);
    // The decode matched the old root's nodes to the copies in the new one, so the record of
    // the edge turned around needs no hashing. The new root is a version something names or
    // hangs on, so it stays the parent and the record is built only once.
    return detail::build_record(old_view, old_root.depth, view, record, vs.scratch,
                                vs.decode_scratch.data(), next.sorted);
  };
  auto built = build();
  if (!built) {
    static_cast<void>(vs.scratch.discard());
    static_cast<void>(vs.decode_scratch.discard());
    if (recover_device_memory(Error{ErrorCode::kUnsupported, built.error()}))
      static_cast<void>(built = build());
  }
  if (!built) {
    graph.set_resident({}, 0);
    return failed(built);
  }
  if (keep) encode_children(root, old_view, child);
  if (next.copy) graph.storage_.swap(next.data);
  graph.set_resident(view, next.depth);
  published_ = slot;
  static_cast<void>(next.data.discard());
  next.copy = next.keyframe = next.runs = false;
  next.explicit_nodes = next.po_exceptions = next.segments = 0;
  next.parent = -1;
  --old_root.children;
  if (keep) {
    old_root.take_record(record);
    old_root.parent = child;
    ++next.children;
  } else {
    vs.destroy(root);
  }
  vs.root = child;
  return {};
}

Result<Snapshot> RewriteEngine::restore(const std::string& name) {
  if (!versions_) return unknown(name);
  auto& vs = *versions_;
  const auto it = vs.names.find(name);
  if (it == vs.names.end()) return unknown(name);
  const int target = it->second;
  std::vector<int> path;
  for (int v = target; v != vs.root; v = vs.all[v]->parent) path.push_back(v);
  // A restore of several hops is all or nothing: the old root stays pinned (by a name no
  // command can give) until the last hop, so a failed hop can walk back to it. The scratch
  // serves every edge, the way back included, and is freed once at the end.
  const int origin = vs.root;
  const bool pin = path.size() > 1;
  if (pin) vs.all[origin]->names.emplace_back();
  const auto finish = [&] {
    if (!versions_) return;
    if (pin) {
      std::erase(versions_->all[origin]->names, std::string());
      prune(origin);
    }
    static_cast<void>(versions_->scratch.discard());
    static_cast<void>(versions_->decode_scratch.discard());
  };
  for (std::size_t i = path.size(); i-- > 0;) {
    auto moved = reroot_child(path[i]);
    if (moved) continue;
    auto error = moved.error();
    std::vector<int> back;
    for (int v = origin; v != vs.root; v = vs.all[v]->parent) back.push_back(v);
    for (std::size_t j = back.size(); j-- > 0;) {
      if (auto undone = reroot_child(back[j]); !undone) {
        // The published graph is still a valid version, but not the one before the restore.
        versions_.reset();
        error.message += "; undoing the restore failed too, so the checkpoints were dropped";
        break;
      }
    }
    finish();
    return std::unexpected(error);
  }
  finish();
  const auto view = graphs_[published_].view();
  return Snapshot{view.node_count - view.first_and, graphs_[published_].depth()};
}

std::vector<CheckpointInfo> RewriteEngine::checkpoints() const {
  std::vector<CheckpointInfo> out;
  if (!versions_) return out;
  for (const auto& [name, v] : versions_->names) {
    const auto& version = *versions_->all[v];
    using enum CheckpointInfo::Storage;
    out.push_back({.name = name,
                   .ands = version.nodes - version.first_and,
                   .depth = version.depth,
                   .bytes = version.bytes(),
                   .storage = v == versions_->root ? live : version.reads_parent() ? delta : full});
  }
  return out;
}

std::size_t RewriteEngine::checkpoint_bytes() const {
  std::size_t bytes = 0;
  if (!versions_) return bytes;
  for (const auto& version : versions_->all) bytes += version ? version->bytes() : 0;
  return bytes;
}

}  // namespace aig::gpu
