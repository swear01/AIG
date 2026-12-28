// Functional reduction: nodes that random simulation cannot tell apart are compared with the
// lowest member of their class, and a node is merged into that member only after a proof.
//
//   simulate -> classes -> candidates -> refutation by a sweep and justification ->
//   window proof -> refinement and SAT -> zero-AND replacements -> commit
//
// Simulation, signatures and counterexamples only decide which pairs are examined. A merge
// rests on a proof alone: the window proof on the device, or UNSAT of the CPU SAT stage
// (fraig_sat.cpp) for the pairs the window proof leaves open.
#include "gpu/rewrite.hpp"

#include <algorithm>
#include <chrono>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <memory>
#include <unordered_map>
#include <thread>
#include <tuple>
#include <utility>

#include "commit.cuh"
#include "fraig.cuh"
#include "fraig_sat.hpp"
#include "internal.cuh"

namespace aig::gpu {
namespace {

using detail::blocks;
using detail::kBlockSize;
using detail::thread_index;
using Word = unsigned long long;
using Clock = std::chrono::steady_clock;

std::uint64_t ns_since(Clock::time_point t) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
}

std::unexpected<Error> backend_error(const Status& status) {
  return std::unexpected(Error{ErrorCode::kUnsupported, status.error()});
}

std::unexpected<Error> invalid(std::string message) {
  return std::unexpected(Error{ErrorCode::kInvalidGraph, std::move(message)});
}

// ---- simulation ------------------------------------------------------------------------

// Words evaluated in one pass over the graph. A node's words fill one cache line.
constexpr std::uint32_t kSweepWords = 8;
constexpr std::uint32_t kSweepPatterns = 64 * kSweepWords;
// Counterexamples stored per round, for the sweeps that fold them into the signatures.
constexpr std::uint32_t kRoundPatterns = 128 * kSweepPatterns;
// Inputs a stored counterexample can name. A justification that asks for more is not stored.
constexpr std::uint32_t kRecordLiterals = 64;
constexpr std::uint32_t kRecordWords = 1 + kRecordLiterals;
__host__ __device__ constexpr Word mix(Word x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

// The value of one input in 64 patterns. Nothing is stored: the word is a function of the
// input and the word index. The first half of the random words is uniform. Every later word
// sets each input with probability 1/8, 1/4, 1/2, 3/4 or 7/8, chosen per input and word, so
// that wide ANDs and ORs leave their constant value.
__device__ Word input_word(NodeId input, std::uint32_t word, std::uint32_t random_words) {
  const Word base = mix((Word{input} << 32) | word);
  Word value = mix(base + 0x9e3779b97f4a7c15ULL);
  if (word < random_words / 2) return value;
  const Word second = mix(base + 2 * 0x9e3779b97f4a7c15ULL);
  const Word third = mix(base + 3 * 0x9e3779b97f4a7c15ULL);
  switch (mix(base ^ 0xbf58476d1ce4e5b9ULL) % 5) {
    case 1: return value & second;
    case 2: return value | second;
    case 3: return value & second & third;
    case 4: return value | second | third;
    default: return value;
  }
}

struct Simulation {
  Word* values;      // kSweepWords per node, overwritten by every sweep
  Word* signatures;  // bit 0: the node's value under pattern 0; the rest: a hash of its words.
                     // Null when a sweep only compares candidates with their representatives.
  std::uint32_t sweep;
};

// The words are hashed with the node's first value removed, so that a node and its
// complement receive the same signature.
__device__ void fold(Simulation s, NodeId node) {
  const Word* value = s.values + std::size_t{node} * kSweepWords;
  Word signature = s.sweep ? s.signatures[node] : value[0] & 1u;
  const Word flip = (signature & 1u) ? ~Word{0} : 0;
  for (std::uint32_t w = 0; w < kSweepWords; ++w) {
    const Word key = mix(Word{s.sweep} * kSweepWords + w + 1);
    signature += mix((value[w] ^ flip) ^ key) << 1;
  }
  s.signatures[node] = signature;
}

__device__ void simulate_and(AigView g, Simulation s, NodeId node) {
  const Lit a = g.fanin0[node], b = g.fanin1[node];
  const Word* left = s.values + std::size_t{a >> 1} * kSweepWords;
  const Word* right = s.values + std::size_t{b >> 1} * kSweepWords;
  const Word flip_left = (a & 1u) ? ~Word{0} : 0, flip_right = (b & 1u) ? ~Word{0} : 0;
  Word* out = s.values + std::size_t{node} * kSweepWords;
  for (std::uint32_t w = 0; w < kSweepWords; ++w)
    out[w] = (left[w] ^ flip_left) & (right[w] ^ flip_right);
  if (s.signatures) fold(s, node);
}

__global__ void fill_inputs(NodeId first_and, Simulation s, std::uint32_t random_words) {
  const NodeId node = thread_index();
  if (node >= first_and) return;
  Word* out = s.values + std::size_t{node} * kSweepWords;
  for (std::uint32_t w = 0; w < kSweepWords; ++w)
    out[w] = node ? input_word(node, s.sweep * kSweepWords + w, random_words) : 0;
}

// A counterexample, or a packed set of them (pack_patterns), owns one bit position of the
// sweep: record i is literals[offsets[i] .. offsets[i + 1]). Its inputs take the recorded
// values there; every other input keeps its random value.
__global__ void apply_sat_patterns(Simulation s, const std::uint32_t* offsets,
                                   const std::uint32_t* literals, std::uint32_t count) {
  const auto i = thread_index();
  if (i >= count) return;
  const Word bit = Word{1} << (i % 64);
  for (auto k = offsets[i]; k < offsets[i + 1]; ++k) {
    const Lit lit = literals[k];
    Word* word = s.values + std::size_t{lit >> 1} * kSweepWords + i / 64;
    if (lit & 1u) atomicOr(word, bit);
    else atomicAnd(word, ~bit);
  }
}

__global__ void fold_inputs(NodeId first_and, Simulation s) {
  const NodeId node = thread_index();
  if (node < first_and) fold(s, node);
}

__global__ void simulate_level(AigView g, const NodeId* nodes, std::uint32_t count,
                               Simulation s) {
  const auto i = thread_index();
  if (i < count) simulate_and(g, s, nodes[i]);
}

// One block walks a run of levels that are each narrower than the block.
__global__ void simulate_narrow(AigView g, const NodeId* nodes, const std::uint32_t* level_end,
                                std::uint32_t first, std::uint32_t last, Simulation s) {
  for (auto level = first; level < last; ++level) {
    const auto i = level_end[level - 1] + threadIdx.x;
    if (i < level_end[level]) simulate_and(g, s, nodes[i]);
    __syncthreads();
  }
}

// ---- classes ---------------------------------------------------------------------------

constexpr Word kEmptyKey = ~Word{0};

// Open addressing from signature to the lowest (level, ID) among the nodes that carry it.
struct ClassTable {
  Word* keys;
  Word* lowest;
  std::size_t capacity;

  __device__ static Word key(Word signature) {
    const Word k = signature | 1u;
    return k == kEmptyKey ? k - 2 : k;
  }
  __device__ std::size_t slot(Word k) const { return __umul64hi(mix(k), capacity); }
};

__global__ void insert_classes(ClassTable table, const Word* signatures,
                               const std::uint32_t* level, std::uint32_t nodes) {
  const NodeId node = thread_index();
  if (node >= nodes) return;
  const Word k = ClassTable::key(signatures[node]);
  const Word rank = (Word{level[node]} << 32) | node;
  for (auto s = table.slot(k);; s = s + 1 == table.capacity ? 0 : s + 1) {
    const Word prior = atomicCAS(table.keys + s, kEmptyKey, k);
    if (prior == kEmptyKey || prior == k) {
      atomicMin(table.lowest + s, rank);
      return;
    }
  }
}

// An AND whose class has a lower member becomes a candidate for that member. flags[i] is set
// for the AND i; a prefix sum turns the flags into positions in the candidate list.
__global__ void find_representatives(AigView g, ClassTable table, const Word* signatures,
                                     Lit* representative, std::uint32_t* flags) {
  const auto i = thread_index();
  const auto ands = g.node_count - g.first_and;
  if (i > ands) return;
  if (i == ands) {
    flags[i] = 0;
    return;
  }
  const NodeId node = g.first_and + i;
  const Word k = ClassTable::key(signatures[node]);
  Lit result = kLitInvalid;
  for (auto s = table.slot(k);; s = s + 1 == table.capacity ? 0 : s + 1) {
    if (table.keys[s] != k) continue;
    const auto lowest = static_cast<NodeId>(table.lowest[s]);
    if (lowest != node)
      result = (lowest << 1) | static_cast<Lit>((signatures[node] ^ signatures[lowest]) & 1u);
    break;
  }
  representative[node] = result;
  flags[i] = result != kLitInvalid;
}

__global__ void list_candidates(AigView g, const Lit* representative,
                                const std::uint32_t* position, NodeId* candidates) {
  const auto i = thread_index();
  if (i >= g.node_count - g.first_and) return;
  const NodeId node = g.first_and + i;
  if (representative[node] != kLitInvalid) candidates[position[i]] = node;
}

// ---- proof by exhaustive simulation of a joint window ------------------------------------

constexpr std::uint8_t kUnknown = 0, kProved = 1, kRefuted = 2;
// Refuted by the justification that runs before the window proof (attempt 0).
constexpr std::uint8_t kJustified = 4;
constexpr std::uint16_t kNone = 0xffff;
constexpr unsigned kFullMask = 0xffffffffu;
// Blocks of threads per multiprocessor for the justification, whose threads each have
// their own working arrays in global memory. The window proof sizes its blocks from shared
// memory instead (WindowLaunch).
constexpr std::uint32_t kProofBlocksPerProcessor = 2;
// The frontier may pass the leaf limit by this factor before the growth gives up on
// coming back under it.
constexpr std::uint32_t kFrontierFactor = 8;
// A large-cone retry borrows the rows of eight threads. Even its largest
// power-of-two table fits in 16-bit slot indices. Node IDs stay 32-bit.
constexpr std::uint32_t kLargeJustifyScale = 8;
using JustifySlot = std::uint16_t;
constexpr std::uint32_t justify_slots(std::uint32_t max_window) {
  std::uint32_t slots = 16;
  while (slots < 4 * max_window) slots *= 2;
  return slots;
}
static_assert(kLargeJustifyScale * justify_slots(kFraigMaxWindow) <= (1u << 16));

// Byte offsets of the arrays of one window, which a warp keeps in shared memory, and the
// bytes of global memory each thread gets: a 64-bit truth table per cone gate for the
// enumeration and room for the window arrays when they do not fit in shared memory.
// JustifyLayout sizes the same scratch for the separate justification kernels.
struct Layout {
  std::uint32_t max_leaves, max_window;
  std::uint32_t nodes, leaves, hash_mask, cone;
  std::uint32_t id, leaf_fanin, leaf_key, gate;
  std::uint32_t fanin, expanded, slot, hash, leaf_node, stack, variable;
  std::uint32_t want;
  std::uint32_t window_bytes, justify_capacity, bytes;

  static Layout make(std::uint32_t max_leaves, std::uint32_t max_window) {
    Layout l{};
    l.max_leaves = max_leaves;
    l.max_window = max_window;
    l.leaves = std::max(kFrontierFactor * max_leaves, 4u);
    l.cone = max_window + 2;
    l.nodes = l.cone + l.leaves + 2;
    std::uint32_t hash = 16;
    while (hash < 2 * l.nodes) hash *= 2;
    l.hash_mask = hash - 1;
    std::uint32_t at = 0;
    const auto take = [&](std::uint32_t count, std::uint32_t size) {
      const auto offset = at;
      at += count * size;
      return offset;
    };
    l.id = take(l.nodes, 4);
    // The leaf list is dead once the window has grown. The gates and the stack of the
    // evaluation that follows take its place.
    l.leaf_fanin = l.gate = take(std::max(2 * l.leaves, l.cone), 4);
    l.leaf_key = l.stack = take(std::max(l.leaves, (l.cone + 3) / 2), 4);
    l.fanin = take(2 * l.nodes, 2);
    l.expanded = take(l.nodes, 2);
    // The hash table is dead too once the window has grown. The slots and the requests take
    // its place: 2 * nodes slots of 2 bytes hold nodes slots and more than nodes requests,
    // one per leaf variable and per gate, and one for the constant.
    l.hash = l.slot = take(hash, 2);
    l.want = l.slot + 2 * l.nodes;
    l.leaf_node = take(l.leaves, 2);
    l.variable = take(max_leaves, 2);
    l.window_bytes = (at + 15) / 16 * 16;
    l.justify_capacity = justify_slots(max_window);
    // The launch sets bytes once it knows whether the window fits in shared memory.
    return l;
  }
};

// One thread's working arrays in global memory. The arrays of the 32 lanes of a warp are
// interleaved element by element, as in resub: lanes that touch the same element share a
// cache line.
struct Rows {
  static constexpr std::uint32_t kLanes = 32;
  std::uint8_t* base;
  std::uint32_t lane;

  template <class T>
  __device__ T& at(std::uint32_t offset, std::uint32_t i) const {
    return *reinterpret_cast<T*>(base + (std::size_t{offset} + std::size_t{i} * sizeof(T)) * kLanes +
                                 lane * sizeof(T));
  }
};

struct ProofInput {
  AigView graph;
  const std::uint32_t* level;
  const Lit* representative;
  const NodeId* candidates;
  std::uint32_t count;
  // Every assignment of the graph's inputs is tried on the candidates that the windows leave
  // open (enumerate_inputs).
  bool enumerated;
};

// The joint window of a candidate and its representative, worked on by one warp. It grows
// from both nodes at once: the leaf whose expansion adds the fewest new leaves goes first,
// ties to the highest level. The proof uses the last frontier that had at most max_leaves
// leaves.
//
// One warp per window, not one thread: a window is a long chain of dependent accesses to
// its arrays, and in global memory each costs an L2 or DRAM round trip (300-600 cycles on a
// 4090) while the lanes of a warp, each on its own window, wait for one another. The arrays
// of a warp's window sit in shared memory, the leaf scan and the hash probes spread over the
// lanes, and the enumeration gives every lane its own words of leaf assignments. The
// counters (nodes, open, fixed, cone) are kept by every lane alike; only lane 0 writes the
// arrays, and a __syncwarp follows each write.
struct WarpWindow {
  ProofInput in;
  Layout layout;
  std::uint8_t* base;  // the window arrays
  Word* values;        // gate g of lane l at values[g * 32 + l]
  std::uint32_t lane;
  std::uint32_t nodes = 0;   // window nodes, leaves and cone
  std::uint32_t open = 0;    // AND leaves, the ones that can be expanded
  std::uint32_t fixed = 0;   // leaves that are inputs
  std::uint32_t cone = 0;    // expanded nodes

  template <class T>
  __device__ T& at(std::uint32_t offset, std::uint32_t i) const {
    return reinterpret_cast<T*>(base + offset)[i];
  }
  __device__ NodeId& id(std::uint32_t i) const { return at<NodeId>(layout.id, i); }
  // Local index and complement bit of a fanin of an expanded node.
  __device__ std::uint16_t& fanin(std::uint32_t i, std::uint32_t side) const {
    return at<std::uint16_t>(layout.fanin, 2 * i + side);
  }
  // The step that expanded the node, or kNone for a leaf.
  __device__ std::uint16_t& expanded(std::uint32_t i) const {
    return at<std::uint16_t>(layout.expanded, i);
  }
  __device__ std::uint16_t& slot(std::uint32_t i) const { return at<std::uint16_t>(layout.slot, i); }
  __device__ std::uint16_t& hash(std::uint32_t i) const { return at<std::uint16_t>(layout.hash, i); }
  __device__ std::uint16_t& leaf_node(std::uint32_t p) const {
    return at<std::uint16_t>(layout.leaf_node, p);
  }
  // The fanin literals of a leaf, kept so that expanding it reads nothing from the graph.
  __device__ Lit& leaf_fanin(std::uint32_t p, std::uint32_t side) const {
    return at<Lit>(layout.leaf_fanin, 2 * p + side);
  }
  // What the growth compares, in one word. Bits 30-31: 1 minus the cost of expanding the
  // leaf, where the cost is the leaves it adds less the one it removes (-1, 0 or 1).
  // Bits 8-29: its level. Bits 0-7: a 4-bit mark of each fanin, which tells without reading
  // the fanins that a node joining the window is not one of them.
  __device__ std::uint32_t& leaf_key(std::uint32_t p) const {
    return at<std::uint32_t>(layout.leaf_key, p);
  }
  __device__ static std::uint32_t mark(NodeId node) { return node * 0x9e3779b1u >> 28; }
  __device__ std::uint32_t& gate(std::uint32_t g) const { return at<std::uint32_t>(layout.gate, g); }
  __device__ std::uint8_t& want(std::uint32_t s) const { return at<std::uint8_t>(layout.want, s); }
  __device__ std::uint16_t& stack(std::uint32_t i) const { return at<std::uint16_t>(layout.stack, i); }
  __device__ std::uint16_t& variable(std::uint32_t i) const {
    return at<std::uint16_t>(layout.variable, i);
  }
  __device__ Word& value(std::uint32_t g) const { return values[std::size_t{g} * 32 + lane]; }

  // The lanes may still be reading the previous window's arrays.
  __device__ void clear_hash() const {
    __syncwarp();
    for (std::uint32_t i = lane; i <= layout.hash_mask; i += 32) hash(i) = 0;
    __syncwarp();
  }

  __device__ std::uint32_t bucket(NodeId node) const {
    return (node * 0x9e3779b1u >> 12) & layout.hash_mask;
  }

  // Linear probing, 32 slots at a time: the first slot that is empty or holds the node ends
  // the probe.
  __device__ std::uint32_t find(NodeId node) const {
    const auto start = bucket(node);
    for (std::uint32_t offset = 0;; offset += 32) {
      const std::uint32_t entry = hash((start + offset + lane) & layout.hash_mask);
      const auto stops = __ballot_sync(kFullMask, !entry || id(entry - 1u) == node);
      if (stops) {
        const auto first = __shfl_sync(kFullMask, entry, __ffs(stops) - 1);
        return first ? first - 1u : kNone;
      }
    }
  }

  // Probes kCount nodes at once, each with 32 / kCount lanes. Gives the index of each node,
  // or kNone and the slot where adding it would put it.
  template <std::uint32_t kCount>
  __device__ void find_many(const NodeId (&targets)[kCount], std::uint32_t (&index)[kCount],
                            std::uint32_t (&free)[kCount]) const {
    constexpr std::uint32_t width = 32 / kCount;
    const auto group = lane / width, member = lane % width;
    NodeId target = targets[0];
#pragma unroll
    for (std::uint32_t k = 1; k < kCount; ++k)
      if (group == k) target = targets[k];
    const bool active = group < kCount;
    const unsigned mine = active ? ((1u << width) - 1u) << (group * width) : 0u;
    const auto start = bucket(target);
    bool resolved = !active;
    std::uint32_t found = kNone, slot = 0;
    for (std::uint32_t offset = 0; __any_sync(kFullMask, !resolved); offset += width) {
      const auto h = (start + offset + member) & layout.hash_mask;
      const std::uint32_t entry = resolved ? 1u : hash(h);
      const auto stops = __ballot_sync(kFullMask, !resolved && (!entry || id(entry - 1u) == target)) & mine;
      const auto first = stops ? static_cast<std::uint32_t>(__ffs(stops) - 1) : lane;
      const auto first_entry = __shfl_sync(kFullMask, entry, first);
      const auto first_h = __shfl_sync(kFullMask, h, first);
      if (!resolved && stops) {
        resolved = true;
        found = first_entry ? first_entry - 1u : kNone;
        slot = first_h;
      }
    }
#pragma unroll
    for (std::uint32_t k = 0; k < kCount; ++k) {
      index[k] = __shfl_sync(kFullMask, found, k * width);
      free[k] = __shfl_sync(kFullMask, slot, k * width);
    }
  }

  // Adds a node at the empty slot `h` that a probe for it ended on. The probe's reads come
  // before the write: a ballot orders the lanes, not their memory accesses.
  __device__ std::uint32_t insert(NodeId node, std::uint32_t h) {
    const auto index = nodes++;
    __syncwarp();
    if (lane == 0) {
      hash(h) = static_cast<std::uint16_t>(index + 1);
      id(index) = node;
      expanded(index) = kNone;
    }
    __syncwarp();
    return index;
  }

  __device__ std::uint32_t add(NodeId node) {
    const auto index = nodes++;
    const auto start = bucket(node);
    for (std::uint32_t offset = 0;; offset += 32) {
      const auto h = (start + offset + lane) & layout.hash_mask;
      const auto empty = __ballot_sync(kFullMask, hash(h) == 0);
      if (!empty) continue;
      __syncwarp();
      if (lane == static_cast<std::uint32_t>(__ffs(empty) - 1)) {
        hash(h) = static_cast<std::uint16_t>(index + 1);
        id(index) = node;
        expanded(index) = kNone;
      }
      __syncwarp();
      return index;
    }
  }

  // What add_leaf needs of a node, read ahead of the probes that decide whether it is new.
  struct Node {
    Lit left, right;
    std::uint32_t level;
  };
  __device__ Node read(NodeId node) const {
    if (node < in.graph.first_and) return {};
    return {in.graph.fanin0[node], in.graph.fanin1[node], in.level[node]};
  }

  // `inside`: how many fanins of the node are in the window, if known (see price).
  __device__ void add_leaf(std::uint32_t index, NodeId node, Node data, std::uint32_t inside = 0) {
    if (node < in.graph.first_and) {
      ++fixed;
      return;
    }
    const auto p = open++;
    if (lane == 0) {
      leaf_node(p) = static_cast<std::uint16_t>(index);
      leaf_fanin(p, 0) = data.left;
      leaf_fanin(p, 1) = data.right;
      leaf_key(p) = (inside << 30) | (min(data.level, (1u << 22) - 1) << 8) |
                    (mark(data.left >> 1) << 4) | mark(data.right >> 1);
    }
    __syncwarp();
  }

  __device__ void price(std::uint32_t p) const {
    const std::uint32_t inside =
        (find(leaf_fanin(p, 0) >> 1) != kNone) + (find(leaf_fanin(p, 1) >> 1) != kNone);
    if (lane == 0) leaf_key(p) = (leaf_key(p) & 0x3fffffffu) | (inside << 30);
    __syncwarp();
  }

  __device__ void remove_leaf(std::uint32_t p) {
    const auto last = --open;
    if (p != last && lane == 0) {
      leaf_node(p) = leaf_node(last);
      leaf_fanin(p, 0) = leaf_fanin(last, 0);
      leaf_fanin(p, 1) = leaf_fanin(last, 1);
      leaf_key(p) = leaf_key(last);
    }
    __syncwarp();
  }

  // Moves a node into the cone. Its fanins join the window as leaves unless they are in it.
  // Returns the nodes that joined. Their leaves come priced.
  __device__ std::uint32_t expand(std::uint32_t index, std::uint32_t step, NodeId* joined) {
    const NodeId node = id(index);
    const Node data = read(node);
    return expand(index, node, data.left, data.right, step, joined);
  }
  __device__ std::uint32_t expand(std::uint32_t index, NodeId node, Lit left, Lit right,
                                  std::uint32_t step, NodeId* joined) {
    ++cone;
    __syncwarp();
    if (lane == 0) expanded(index) = static_cast<std::uint16_t>(step);
    __syncwarp();
    if (node < in.graph.first_and) return 0;  // the constant
    // Both fanins are read at once, and then one probe looks for them and for their fanins,
    // which the new leaves are priced by: the window gains no other node in between.
    const NodeId c0 = left >> 1, c1 = right >> 1;
    const Node d0 = read(c0), d1 = read(c1);
    const NodeId targets[6] = {c0, c1, d0.left >> 1, d0.right >> 1, d1.left >> 1, d1.right >> 1};
    std::uint32_t index_of[6], free[6];
    find_many(targets, index_of, free);
    const bool new0 = index_of[0] == kNone;
    const bool new1 = c1 == c0 ? false : index_of[1] == kNone;
    const auto inside = [&](std::uint32_t k) -> std::uint32_t {
      return index_of[k] != kNone || (new0 && targets[k] == c0) || (new1 && targets[k] == c1);
    };
    std::uint32_t count = 0;
    std::uint32_t local0 = index_of[0], local1 = c1 == c0 ? kNone : index_of[1];
    if (new0) {
      local0 = insert(c0, free[0]);
      add_leaf(local0, c0, d0, inside(2) + inside(3));
      joined[count++] = c0;
    }
    if (c1 == c0) local1 = local0;
    if (new1) {
      // The two probes ended on the same empty slot, which the first fanin now holds.
      local1 = new0 && free[1] == free[0] ? add(c1) : insert(c1, free[1]);
      add_leaf(local1, c1, d1, inside(4) + inside(5));
      joined[count++] = c1;
    }
    if (lane == 0) {
      fanin(index, 0) = static_cast<std::uint16_t>((local0 << 1) | (left & 1u));
      fanin(index, 1) = static_cast<std::uint16_t>((local1 << 1) | (right & 1u));
    }
    __syncwarp();
    return count;
  }

  // Grows the window. `frontier` receives the step of the proof frontier; the result says
  // whether that frontier consists of inputs only, so a mismatch there is a real pattern.
  __device__ bool grow(NodeId node, NodeId other, std::uint32_t& root, std::uint32_t& mate,
                       std::uint32_t& frontier) {
    NodeId joined[2];
    root = add(node);
    expand(root, 0, joined);
    mate = find(other);
    if (other == 0 || other >= in.graph.first_and) {
      if (mate == kNone) {
        mate = add(other);
        expand(mate, 0, joined);
      } else {
        for (std::uint32_t at = 0; at < open; at += 32) {
          const auto p = at + lane;
          const auto hit = __ballot_sync(kFullMask, p < open && leaf_node(p) == mate);
          if (!hit) continue;
          remove_leaf(at + __ffs(hit) - 1);
          break;
        }
        expand(mate, 0, joined);
      }
    } else if (mate == kNone) {
      mate = add(other);
      add_leaf(mate, other, read(other));
    }
    for (std::uint32_t p = 0; p < open; ++p) price(p);

    frontier = 0;
    std::uint32_t steps = 0, joined_count = 0, first_new = open;
    for (;;) {
      const std::uint32_t marks[2] = {joined_count > 0 ? mark(joined[0]) : 16u,
                                      joined_count > 1 ? mark(joined[1]) : 16u};
      // The best leaf: the highest key above the marks, the lowest position among equals.
      std::uint32_t lane_order = 0, lane_best = ~0u;
      for (std::uint32_t p = lane; p < open; p += 32) {
        auto key = leaf_key(p);
        if (p < first_new) {
          const auto left = (key >> 4) & 15u, right = key & 15u;
          if (left == marks[0] || left == marks[1] || right == marks[0] || right == marks[1]) {
            std::uint32_t fall = 0;
            for (std::uint32_t k = 0; k < joined_count; ++k)
              fall += (leaf_fanin(p, 0) >> 1 == joined[k]) + (leaf_fanin(p, 1) >> 1 == joined[k]);
            if (fall) {
              key += fall << 30;
              leaf_key(p) = key;
            }
          }
        }
        if ((key >> 8) > lane_order) {
          lane_order = key >> 8;
          lane_best = p;
        }
      }
      const auto best_order = __reduce_max_sync(kFullMask, lane_order);
      const std::uint32_t best =
          best_order ? __reduce_min_sync(kFullMask, lane_order == best_order ? lane_best : ~0u) : kNone;
      __syncwarp();
      const int best_cost = 1 - static_cast<int>(best_order >> 22);
      const auto leaves = open + fixed;
      if (best == kNone) {
        if (leaves > layout.max_leaves) return false;
        frontier = steps;
        return true;
      }
      // Inputs never leave the frontier, so more of them than the limit ends the search
      // for a later frontier within it.
      if (fixed > layout.max_leaves || cone >= layout.max_window ||
          leaves + best_cost > kFrontierFactor * layout.max_leaves || nodes + 2 > layout.nodes)
        return false;
      const std::uint32_t index = leaf_node(best);
      const Lit left = leaf_fanin(best, 0), right = leaf_fanin(best, 1);
      const NodeId node = id(index);
      __syncwarp();
      remove_leaf(best);
      ++steps;
      first_new = open;
      // The new leaves come priced.
      joined_count = expand(index, node, left, right, steps, joined);
      if (open + fixed <= layout.max_leaves) frontier = steps;
    }
  }
};

// Proves or refutes that `node` equals its representative, up to the recorded phase. Called
// by all lanes of a warp; the result is the same in every lane.
// The leaves of the proof frontier are a cut of both nodes: every fanin of an expanded node
// is in the window. Both nodes are evaluated for every assignment of the leaves, so equal
// outputs on all of them mean equal functions of the inputs. A mismatch settles nothing
// unless every leaf is an input. With `record` (lane 0's), a refutation writes its input
// values there: record[0] literals follow, each an input with its value in bit 0. The
// pattern is the first mismatch in the order of the enumeration.
__device__ std::uint8_t prove_by_window(ProofInput in, Layout layout, std::uint8_t* base,
                                        Word* values, NodeId node, std::uint32_t* record) {
  const auto lane = threadIdx.x % 32;
  const Lit target = in.representative[node];
  WarpWindow window{in, layout, base, values, lane};
  window.clear_hash();
  std::uint32_t root = 0, mate = 0, frontier = 0;
  const bool global = window.grow(node, target >> 1, root, mate, frontier);

  // Number the leaves and order the gates below the two nodes, fanins first. A slot below
  // max_leaves is a leaf variable, `zero` is the constant, the others are gates. A depth-
  // first walk is one chain of steps, so lane 0 takes it alone.
  for (std::uint32_t i = lane; i < window.nodes; i += 32) window.slot(i) = kNone;
  __syncwarp();
  const std::uint32_t zero = layout.max_leaves + layout.cone;
  std::uint32_t variables = 0, gates = 0;
  bool too_many = false;
  if (lane == 0) {
    for (const auto start : {root, mate}) {
      std::uint32_t depth = 0;
      window.stack(depth++) = static_cast<std::uint16_t>(start);
      while (depth && !too_many) {
        const std::uint32_t i = window.stack(depth - 1);
        if (window.slot(i) != kNone) {
          --depth;
          continue;
        }
        if (window.id(i) == 0) {
          window.slot(i) = static_cast<std::uint16_t>(zero);
          --depth;
          continue;
        }
        if (window.expanded(i) > frontier) {
          if (variables == layout.max_leaves) {
            too_many = true;
            break;
          }
          window.variable(variables) = static_cast<std::uint16_t>(i);
          window.slot(i) = static_cast<std::uint16_t>(variables++);
          --depth;
          continue;
        }
        const std::uint32_t left = window.fanin(i, 0), right = window.fanin(i, 1);
        const std::uint32_t left_slot = window.slot(left >> 1);
        if (left_slot == kNone) {
          window.stack(depth++) = static_cast<std::uint16_t>(left >> 1);
          continue;
        }
        const std::uint32_t right_slot = window.slot(right >> 1);
        if (right_slot == kNone) {
          window.stack(depth++) = static_cast<std::uint16_t>(right >> 1);
          continue;
        }
        window.gate(gates) =
            ((left_slot << 1) | (left & 1u)) | (((right_slot << 1) | (right & 1u)) << 16);
        window.slot(i) = static_cast<std::uint16_t>(layout.max_leaves + gates++);
        --depth;
      }
      if (too_many) break;
    }
  }
  __syncwarp();
  if (__shfl_sync(kFullMask, too_many, 0)) return kUnknown;
  variables = __shfl_sync(kFullMask, variables, 0);
  gates = __shfl_sync(kFullMask, gates, 0);
  const std::uint32_t first = window.slot(root), second = window.slot(mate);
  const std::uint32_t phase = target & 1u;

  // Evaluates the gates in this lane's column for one word of leaf values and returns the
  // bits where the two nodes differ.
  const auto evaluate = [&](auto leaf) {
    const auto read = [&](std::uint32_t operand) {
      const auto s = operand >> 1;
      const Word v = s < layout.max_leaves ? leaf(s)
                     : s == zero ? Word{0} : window.value(s - layout.max_leaves);
      return (operand & 1u) ? ~v : v;
    };
    for (std::uint32_t g = 0; g < gates; ++g) {
      const auto operands = window.gate(g);
      window.value(g) = read(operands & 0xffffu) & read(operands >> 16);
    }
    return read(first << 1) ^ read((second << 1) | phase);
  };

  // Most candidates differ, and many of them on few patterns: a node that is one only
  // when a dozen leaves agree would be found after half the enumeration on average. Ask
  // for the two nodes to differ and push that request down to the leaves, at each gate
  // that must be zero through one fanin. The pattern this gives is then simulated like any
  // other, so a wrong guess costs one pass and proves nothing. The requests go from each
  // gate to the gates below it, one at a time, so lane 0 takes this alone too.
  bool guessed = false;
  if (lane == 0) {
    for (std::uint32_t attempt = 0; attempt < 2 && !guessed; ++attempt) {
      const std::uint32_t wanted[2] = {attempt, attempt ^ phase ^ 1u};
      if ((first == zero && wanted[0]) || (second == zero && wanted[1])) continue;
      for (std::uint32_t s = 0; s < layout.max_leaves + gates; ++s) window.want(s) = 0;
      window.want(zero) = 2;
      const auto ask = [&](std::uint32_t operand, std::uint32_t value) {
        auto& w = window.want(operand >> 1);
        if (!w) w = static_cast<std::uint8_t>(2u | (value ^ (operand & 1u)));
      };
      // 0: free, 2: zero, 3: one, as seen through the operand's complement bit.
      const auto seen = [&](std::uint32_t operand) -> std::uint32_t {
        const std::uint32_t w = window.want(operand >> 1);
        return w ? w ^ (operand & 1u) : 0u;
      };
      ask(first << 1, wanted[0]);
      ask(second << 1, wanted[1]);
      for (std::uint32_t g = gates; g-- > 0;) {
        const std::uint32_t w = window.want(layout.max_leaves + g);
        if (!w) continue;
        const auto operands = window.gate(g);
        const std::uint32_t left = operands & 0xffffu, right = operands >> 16;
        if (w & 1u) {
          ask(left, 1);
          ask(right, 1);
          continue;
        }
        const auto l = seen(left), r = seen(right);
        if (l == 2 || r == 2) continue;
        if (!l) ask(left, 0);
        else if (!r) ask(right, 0);
      }
      guessed = evaluate([&](std::uint32_t v) {
                  return (window.want(v) & 1u) ? ~Word{0} : Word{0};
                }) != 0;
    }
    if (guessed && global && record) {
      record[0] = variables;
      for (std::uint32_t v = 0; v < variables; ++v)
        record[1 + v] = (window.id(window.variable(v)) << 1) | (window.want(v) & 1u);
    }
  }
  if (__shfl_sync(kFullMask, guessed, 0)) return global ? kRefuted : kUnknown;

  // The proof: every assignment of the leaves, 64 per word, one word per lane at a time.
  constexpr Word kVariable[6] = {0xaaaaaaaaaaaaaaaaULL, 0xccccccccccccccccULL,
                                 0xf0f0f0f0f0f0f0f0ULL, 0xff00ff00ff00ff00ULL,
                                 0xffff0000ffff0000ULL, 0xffffffff00000000ULL};
  const std::uint32_t words = variables <= 6 ? 1u : 1u << (variables - 6);
  // enumerate_inputs also settles a pair whose leaves are all inputs, on many blocks instead of
  // this one warp. Only what a single round covers is done here.
  if (words > 32 && global && in.enumerated) return kUnknown;
  for (std::uint32_t round = 0; round < words; round += 32) {
    const auto word = round + lane;
    const Word differ = word < words ? evaluate([&](std::uint32_t v) {
      return v < 6 ? kVariable[v] : ((word >> (v - 6)) & 1u ? ~Word{0} : Word{0});
    }) : Word{0};
    const auto hit = __ballot_sync(kFullMask, differ != 0);
    if (!hit) continue;
    if (!global) return kUnknown;
    const auto winner = static_cast<std::uint32_t>(__ffs(hit) - 1);
    const auto found = round + winner;
    const auto bit =
        static_cast<std::uint32_t>(__ffsll(static_cast<long long>(__shfl_sync(kFullMask, differ, winner))) - 1);
    if (record && lane == 0) {
      record[0] = variables;
      for (std::uint32_t v = 0; v < variables; ++v)
        record[1 + v] = (window.id(window.variable(v)) << 1) |
                        ((v < 6 ? bit >> v : found >> (v - 6)) & 1u);
    }
    return kRefuted;
  }
  return kProved;
}

// The rows of a warp's 32 threads hold its truth tables, and its window arrays when they
// do not fit in shared memory.
struct WarpArrays {
  std::uint8_t* base;
  Word* values;
};
__device__ WarpArrays warp_arrays(std::uint8_t* scratch, Layout layout, bool shared_windows,
                                  std::uint8_t* window_memory) {
  auto* rows = scratch + std::size_t{thread_index() / Rows::kLanes} * layout.bytes * Rows::kLanes;
  auto* values = reinterpret_cast<Word*>(rows);
  auto* base = shared_windows ? window_memory + threadIdx.x / Rows::kLanes * layout.window_bytes
                              : rows + std::size_t{layout.cone} * sizeof(Word) * Rows::kLanes;
  return {base, values};
}

struct ProofCounts {
  std::uint32_t next, proved, refuted, unknown;
};

// Every warp takes the next unexamined candidate until none is left. The cost of one
// candidate varies by orders of magnitude, so a fixed share per warp would leave most of
// the device waiting for a few warps.
//
// A refuted candidate competes for one of `owner_count` pattern slots. The lowest candidate
// index wins a slot, which makes the stored patterns independent of the schedule.
__global__ void prove_candidates(ProofInput in, Layout layout, std::uint8_t* scratch,
                                 bool shared_windows, std::uint8_t* status, ProofCounts* counts,
                                 std::uint32_t* owners, std::uint32_t owner_count,
                                 const std::uint32_t* list, std::uint32_t count) {
  extern __shared__ __align__(16) std::uint8_t window_memory[];
  const auto arrays = warp_arrays(scratch, layout, shared_windows, window_memory);
  const auto lane = threadIdx.x % Rows::kLanes;
  std::uint32_t tally[3] = {};
  for (;;) {
    std::uint32_t k = 0;
    if (lane == 0) k = atomicAdd(&counts->next, 1u);
    k = __shfl_sync(kFullMask, k, 0);
    if (k >= count) break;
    const auto i = list[k];
    const auto result = prove_by_window(in, layout, arrays.base, arrays.values, in.candidates[i], nullptr);
    if (lane) continue;
    status[i] = result;
    ++tally[result];
    if (result == kRefuted && owner_count) atomicMin(owners + i % owner_count, i);
  }
  if (lane) return;
  if (tally[kProved]) atomicAdd(&counts->proved, tally[kProved]);
  if (tally[kRefuted]) atomicAdd(&counts->refuted, tally[kRefuted]);
  if (tally[kUnknown]) atomicAdd(&counts->unknown, tally[kUnknown]);
}

// The logic below the open candidates and their representatives, renumbered: constant and
// inputs keep their IDs, the ANDs follow level by level.
struct OpenCone {
  std::uint32_t* counts;     // open candidates, ANDs, levels with ANDs
  std::uint32_t* open;       // the open candidates, as indices into the candidate list
  std::uint32_t* found;      // per open candidate an assignment that separates it, or kNone
  std::uint32_t* slot;       // per node its new ID; 0 if the cone leaves it out
  std::uint32_t *fanin0, *fanin1;  // literals of new IDs
  std::uint32_t* level_end;  // of ANDs, from 0

  static constexpr std::uint32_t kNone = ~0u;
};

// One block walks the levels down to mark the cone, then up to number it.
__global__ void gather_cone(ProofInput in, const std::uint8_t* status, const NodeId* order,
                            const std::uint32_t* order_end, std::uint32_t levels, OpenCone cone) {
  __shared__ std::uint32_t open, ands;
  const auto g = in.graph;
  const auto lane = threadIdx.x;
  if (lane == 0) open = ands = 0;
  for (std::size_t n = lane; n < g.node_count; n += blockDim.x) cone.slot[n] = 0;
  __syncthreads();
  for (std::size_t i = lane; i < in.count; i += blockDim.x) {
    if (status[i] != kUnknown) continue;
    const auto k = atomicAdd(&open, 1u);
    cone.open[k] = static_cast<std::uint32_t>(i);
    cone.found[k] = OpenCone::kNone;
    cone.slot[in.candidates[i]] = 1;
    cone.slot[in.representative[in.candidates[i]] >> 1] = 1;
  }
  __syncthreads();
  for (auto level = levels; --level;) {
    for (std::size_t j = std::size_t{order_end[level - 1]} + lane; j < order_end[level];
         j += blockDim.x) {
      if (!cone.slot[order[j]]) continue;
      cone.slot[g.fanin0[order[j]] >> 1] = 1;
      cone.slot[g.fanin1[order[j]] >> 1] = 1;
    }
    __syncthreads();
  }
  for (std::size_t n = lane; n < g.first_and; n += blockDim.x)
    cone.slot[n] = static_cast<std::uint32_t>(n);
  __syncthreads();
  const auto renamed = [&](Lit x) { return (cone.slot[x >> 1] << 1) | (x & 1u); };
  std::uint32_t used = 0, end = 0;
  if (lane == 0) cone.level_end[0] = 0;
  for (std::uint32_t level = 1; level < levels; ++level) {
    for (std::size_t j = std::size_t{order_end[level - 1]} + lane; j < order_end[level];
         j += blockDim.x) {
      const auto n = order[j];
      if (!cone.slot[n]) continue;
      const auto k = atomicAdd(&ands, 1u);
      cone.fanin0[k] = renamed(g.fanin0[n]);
      cone.fanin1[k] = renamed(g.fanin1[n]);
      cone.slot[n] = g.first_and + k;
    }
    __syncthreads();
    if (ands != end) {
      end = ands;
      if (lane == 0) cone.level_end[used + 1] = end;
      ++used;
    }
    __syncthreads();
  }
  if (lane == 0) {
    cone.counts[0] = open;
    cone.counts[1] = ands;
    cone.counts[2] = used;
  }
}

// Evaluates the cone under every assignment of the inputs, 64 per block at a time in a row of
// its own, and keeps the lowest assignment that separates each open pair. Assignment k gives
// input i the value of bit i - 1 of k.
__global__ void enumerate_inputs(ProofInput in, OpenCone cone, std::uint32_t open,
                                 std::uint32_t ands, std::uint32_t levels, std::uint32_t words,
                                 Word* rows) {
  const auto first_and = in.graph.first_and;
  const auto lane = threadIdx.x;
  auto* row = rows + std::size_t{blockIdx.x} * (std::size_t{first_and} + ands);
  const auto read = [&](Lit x) { return row[x >> 1] ^ ((x & 1u) ? ~Word{0} : Word{0}); };
  for (auto w = blockIdx.x; w < words; w += gridDim.x) {
    for (std::size_t n = lane; n < first_and; n += blockDim.x) {
      Word bits = 0;
      for (std::uint32_t b = 0; n && b < 64; ++b)
        bits |= Word{((w * 64 + b) >> (n - 1)) & 1u} << b;
      row[n] = bits;
    }
    __syncthreads();
    for (std::uint32_t level = 0; level < levels; ++level) {
      for (std::size_t k = std::size_t{cone.level_end[level]} + lane; k < cone.level_end[level + 1];
           k += blockDim.x)
        row[first_and + k] = read(cone.fanin0[k]) & read(cone.fanin1[k]);
      __syncthreads();
    }
    for (std::size_t i = lane; i < open; i += blockDim.x) {
      const auto n = in.candidates[cone.open[i]];
      const auto target = in.representative[n];
      const auto differ = row[cone.slot[n]] ^ read((cone.slot[target >> 1] << 1) | (target & 1u));
      if (differ)
        atomicMin(cone.found + i,
                  w * 64 + static_cast<std::uint32_t>(__ffsll(static_cast<long long>(differ)) - 1));
    }
    __syncthreads();
  }
}

__global__ void settle_open(OpenCone cone, std::uint32_t open, std::uint8_t* status) {
  const auto i = thread_index();
  if (i < open) status[cone.open[i]] = cone.found[i] == OpenCone::kNone ? kProved : kRefuted;
}

// A proved candidate becomes a replacement without ANDs: its users read the representative.
__global__ void list_merges(ProofInput in, const std::uint8_t* status, std::uint32_t* merged,
                            ReplacementRecord* records, std::uint32_t* winner_by_root) {
  const auto i = thread_index();
  if (i >= in.count || status[i] != kProved) return;
  const NodeId node = in.candidates[i];
  const Lit target = in.representative[node];
  const auto index = atomicAdd(merged, 1u);
  records[index] = {.match = {node, 0, in.level[target >> 1], 0, 0},
                    .output = target, .and_count = 0, .ands = {}};
  winner_by_root[node] = index + 1;
}

// An open candidate that differs from its representative in the sweep is refuted: every
// bit of the sweep is a value of the primary inputs.
__global__ void split_open(const Word* values, const NodeId* candidates, const Lit* representative,
                           std::uint32_t count, std::uint8_t* status, std::uint32_t* split) {
  const auto i = thread_index();
  if (i >= count || status[i] != kUnknown) return;
  const NodeId node = candidates[i];
  const Lit target = representative[node];
  const Word* a = values + std::size_t{node} * kSweepWords;
  const Word* b = values + std::size_t{target >> 1} * kSweepWords;
  const Word flip = (target & 1u) ? ~Word{0} : 0;
  Word differ = 0;
  for (std::uint32_t w = 0; w < kSweepWords; ++w) differ |= a[w] ^ b[w] ^ flip;
  if (!differ) return;
  status[i] = kRefuted;
  atomicAdd(split, 1u);
}

// ---- refutation by justification over the whole cone -----------------------------------
//
// A candidate the window proof leaves open is most often a node that is rarely one, such as
// a wide AND of inputs, against the constant. Ask the two nodes to differ and push the
// request down to the inputs over the whole cone: an AND asked for one asks both fanins for
// one, an AND asked for zero asks one fanin for zero (one already asked for zero if there is
// one). The nodes are visited from the highest ID down, so every request a node receives is
// in before it passes its own on. If no node is asked for both values, every asked node takes
// its asked value whenever the asked inputs do, by induction from the inputs up: the inputs
// are a counterexample, and the candidate is refuted without simulation. A conflict or a cone
// beyond the working arrays leaves it open, so a wrong guess proves nothing.
// Justification attempts per open candidate, each guided by another simulated pattern.
constexpr std::uint32_t kJustifyAttempts = 64;
// The passes of attempts over the open pairs go on while the last two (one per polarity of
// the pair) refuted at least 1/kJustifyYield of the pairs per attempt.
constexpr std::uint32_t kJustifyYield = 32;
constexpr std::uint8_t kTooLarge = 3;  // the cone outgrew the working arrays of one thread

struct JustifyLayout {
  std::uint32_t capacity, budget;  // hash slots and asked nodes
  std::uint32_t keys, wants, heap, used, bytes;
  static JustifyLayout make(std::uint32_t capacity) {
    JustifyLayout l{};
    l.capacity = capacity;
    l.budget = l.capacity / 2;
    std::uint32_t at = 0;
    const auto take = [&](std::uint32_t count, std::uint32_t size) {
      const auto offset = at;
      at += count * size;
      return offset;
    };
    l.keys = take(l.capacity, 4);
    l.heap = take(l.budget, 4);
    l.used = take(l.budget, sizeof(JustifySlot));
    l.wants = take(l.capacity, 1);
    l.bytes = (at + 7) / 8 * 8;
    return l;
  }
};

__device__ std::uint8_t justify(AigView g, const std::uint32_t* level, const Word* values,
                                JustifyLayout l, Rows rows,
                                NodeId node, Lit target, std::uint32_t attempt,
                                std::uint32_t* record = nullptr) {
  const auto value_of = [&](Lit lit) -> std::uint32_t {
    const auto bit = attempt % kSweepPatterns;
    return ((values[std::size_t{lit >> 1} * kSweepWords + bit / 64] >> (bit % 64)) ^ lit) & 1u;
  };
  const auto key = [&](std::uint32_t s) -> NodeId& { return rows.at<NodeId>(l.keys, s); };
  const auto want = [&](std::uint32_t s) -> std::uint8_t& { return rows.at<std::uint8_t>(l.wants, s); };
  const auto heap = [&](std::uint32_t i) -> NodeId& { return rows.at<NodeId>(l.heap, i); };
  const auto used = [&](std::uint32_t i) -> JustifySlot& { return rows.at<JustifySlot>(l.used, i); };
  const std::uint32_t mask = l.capacity - 1;
  std::uint32_t asked = 0, heap_size = 0;
  bool ok = true, over = false;
  // The slot of `n`, inserting it when absent; capacity if the budget is spent.
  const auto find = [&](NodeId n, bool insert) -> std::uint32_t {
    for (std::uint32_t s = (n * 0x9e3779b1u) & mask;; s = (s + 1) & mask) {
      if (key(s) == n) return s;
      if (key(s) != ~NodeId{0}) continue;
      if (!insert) return l.capacity;
      if (asked == l.budget) return l.capacity;
      key(s) = n;
      want(s) = 0;
      used(asked++) = static_cast<JustifySlot>(s);
      // Inputs count against the budget and can conflict, but have no fanins
      // to ask. Only ANDs need a turn in the max-heap.
      if (n < g.first_and) return s;
      auto i = heap_size++;
      while (i && heap((i - 1) / 2) < n) {
        heap(i) = heap((i - 1) / 2);
        i = (i - 1) / 2;
      }
      heap(i) = n;
      return s;
    }
  };
  // Asks `lit` for `value`; false on a conflict or when the budget is spent.
  const auto ask = [&](Lit lit, std::uint32_t value) {
    value ^= lit & 1u;
    const NodeId n = lit >> 1;
    if (n == 0) return value == 0;
    const auto s = find(n, true);
    if (s == l.capacity) { over = true; return false; }
    auto& w = want(s);
    if (w && w != 1 + value) return false;
    w = static_cast<std::uint8_t>(1 + value);
    return true;
  };
  // What `lit` is asked for: 0 none, 1 zero, 2 one.
  const auto asked_for = [&](Lit lit) -> std::uint32_t {
    const NodeId n = lit >> 1;
    std::uint32_t w = n == 0 ? 1u : 0u;
    if (n) {
      const auto s = find(n, false);
      if (s != l.capacity) w = want(s);
    }
    return w && (lit & 1u) ? 3 - w : w;
  };
  // Against the constant, only one value of the node differs from it.
  const std::uint32_t root_value = (target >> 1) == 0 ? (target & 1u) ^ 1u : attempt & 1u;
  ok = ask(node << 1, root_value) && ask(target, root_value ^ 1u);
  for (std::uint32_t step = 0; ok && heap_size; ++step) {
    const NodeId n = heap(0);
    // Pop.
    const NodeId last = heap(--heap_size);
    for (std::uint32_t i = 0;;) {
      auto c = 2 * i + 1;
      if (c >= heap_size) {
        if (heap_size) heap(i) = last;
        break;
      }
      if (c + 1 < heap_size && heap(c + 1) > heap(c)) ++c;
      if (heap(c) <= last) {
        heap(i) = last;
        break;
      }
      heap(i) = heap(c);
      i = c;
    }
    const std::uint32_t w = want(find(n, false));
    const Lit a = g.fanin0[n], b = g.fanin1[n];
    if (w == 2) {
      ok = ask(a, 1) && ask(b, 1);
      continue;
    }
    const auto x = asked_for(a), y = asked_for(b);
    if (x == 1 || y == 1) continue;
    if (x == 2 && y == 2) {
      ok = false;
      continue;
    }
    bool left;
    if (x == 2) left = false;
    else if (y == 2) left = true;
    else if (values && value_of(a) != value_of(b)) left = value_of(a) == 0;
    else if (attempt < 2) {
      const auto la = level[a >> 1], lb = level[b >> 1];
      left = la != lb ? la < lb : a < b;
    } else {
      left = (mix((Word{n} << 8) | attempt) & 1u) != 0;
    }
    ok = ask(left ? a : b, 0);
  }
  if (ok && record) {
    // A counterexample with more inputs than a record holds is not stored.
    std::uint32_t n = 0;
    for (std::uint32_t i = 0; i < asked; ++i) {
      const NodeId k = key(used(i));
      if (k >= g.first_and) continue;
      if (n < kRecordLiterals) record[1 + n] = (k << 1) | (want(used(i)) - 1u);
      ++n;
    }
    record[0] = n;
  }
  for (std::uint32_t i = 0; i < asked; ++i) key(used(i)) = ~NodeId{0};
  if (!ok && over) return kTooLarge;
  return ok ? kRefuted : kUnknown;
}


struct OpenCounts {
  std::uint32_t next, refuted, open;
};

// Lists the candidates the justification left open, a cone too large for it included.
__global__ void list_unsettled(std::uint8_t* status, std::uint32_t count, std::uint32_t* list,
                               OpenCounts* counts) {
  const auto i = thread_index();
  if (i >= count) return;
  if (status[i] == kTooLarge) status[i] = kUnknown;
  if (status[i] == kUnknown) list[atomicAdd(&counts->open, 1u)] = i;
}

// Lists the open candidates.
__global__ void list_open(const std::uint8_t* status, std::uint32_t count, std::uint32_t* list,
                          OpenCounts* counts) {
  const auto i = thread_index();
  if (i < count && status[i] == kUnknown) list[atomicAdd(&counts->open, 1u)] = i;
}

// Attempts `first` to `first + batch - 1` of justification for the open candidates of the
// list, one (candidate, attempt) item per thread at a time. Attempt k follows pattern k of the
// simulation where it has the choice.
__global__ void justify_open(AigView g, const std::uint32_t* level, const Word* values,
                             const Lit* representative, const NodeId* candidates,
                             const std::uint32_t* list, std::uint32_t count, std::uint32_t first,
                             std::uint32_t batch, JustifyLayout layout, std::uint8_t* scratch,
                             std::uint8_t* status) {
  const auto thread = thread_index();
  const Rows rows{scratch + std::size_t{thread / Rows::kLanes} * layout.bytes * Rows::kLanes,
                  thread % Rows::kLanes};
  for (std::uint32_t s = 0; s < layout.capacity; ++s) rows.at<NodeId>(layout.keys, s) = ~NodeId{0};
  const std::size_t items = std::size_t{count} * batch;
  for (std::size_t item = thread; item < items; item += std::size_t{gridDim.x} * blockDim.x) {
    const auto i = list ? list[item % count] : static_cast<std::uint32_t>(item % count);
    if (status[i] != kUnknown) continue;
    const NodeId node = candidates[i];
    const auto attempt = first + static_cast<std::uint32_t>(item / count);
    const auto result = justify(g, level, values, layout, rows, node, representative[node], attempt);
    // A refutation and a cone too large may race for one candidate; either is sound.
    if (result != kUnknown) status[i] = result;
  }
}

// Before the window proof: attempt 0 for every candidate the sweep did not split. A
// refutation competes for a pattern slot as in prove_candidates.
__global__ void justify_first(AigView g, const std::uint32_t* level, const Word* values,
                              const Lit* representative, const NodeId* candidates,
                              std::uint32_t count, JustifyLayout layout, std::uint8_t* scratch,
                              std::uint8_t* status, std::uint32_t* owners,
                              std::uint32_t owner_count, std::uint32_t* next) {
  const auto thread = thread_index();
  const Rows rows{scratch + std::size_t{thread / Rows::kLanes} * layout.bytes * Rows::kLanes,
                  thread % Rows::kLanes};
  for (std::uint32_t s = 0; s < layout.capacity; ++s) rows.at<NodeId>(layout.keys, s) = ~NodeId{0};
  for (;;) {
    const auto i = atomicAdd(next, 1u);
    if (i >= count) break;
    if (status[i] != kUnknown) continue;
    const NodeId node = candidates[i];
    auto result = justify(g, level, values, layout, rows, node, representative[node], 0);
    if (result == kRefuted) {
      result = kJustified;
      if (owner_count) atomicMin(owners + i % owner_count, i);
    }
    if (result != kUnknown) status[i] = result;
  }
}

// The candidates that own a pattern slot, listed for the kernels that store their patterns.
__global__ void list_owned(const std::uint32_t* owners, std::uint32_t owner_count,
                           std::uint32_t* owned, std::uint32_t* count) {
  const auto slot = thread_index();
  if (slot >= owner_count || owners[slot] == ~0u) return;
  owned[atomicAdd(count, 1u)] = owners[slot];
}

// Repeats the refutation of the listed owners that justification refuted and stores their
// patterns. The order of the stored patterns does not affect the classes.
__global__ void record_justified(ProofInput in, const std::uint32_t* owned, std::uint32_t count,
                                 const std::uint8_t* status, const Word* values,
                                 JustifyLayout layout, std::uint8_t* scratch,
                                 std::uint32_t* records, std::uint32_t* stored) {
  const auto thread = thread_index();
  const Rows rows{scratch + std::size_t{thread / Rows::kLanes} * layout.bytes * Rows::kLanes,
                  thread % Rows::kLanes};
  bool cleared = false;
  std::uint32_t record[kRecordWords] = {};
  for (std::uint32_t k = thread; k < count; k += gridDim.x * blockDim.x) {
    const auto i = owned[k];
    if (status[i] != kJustified) continue;
    if (!cleared) {
      for (std::uint32_t s = 0; s < layout.capacity; ++s) rows.at<NodeId>(layout.keys, s) = ~NodeId{0};
      cleared = true;
    }
    const NodeId node = in.candidates[i];
    if (justify(in.graph, in.level, values, layout, rows, node, in.representative[node], 0,
                record) == kRefuted && record[0] <= kRecordLiterals) {
      auto* out = records + std::size_t{atomicAdd(stored, 1u)} * kRecordWords;
      for (std::uint32_t w = 0; w <= record[0]; ++w) out[w] = record[w];
    }
  }
}

// The same for the listed owners the window proof refuted, `first` onwards: the windows go one
// at a time through the whole warp.
__global__ void record_windows(ProofInput in, Layout layout, std::uint8_t* scratch,
                               bool shared_windows, const std::uint32_t* owned, std::uint32_t first,
                               std::uint32_t count, const std::uint8_t* status,
                               std::uint32_t* records, std::uint32_t* stored) {
  extern __shared__ __align__(16) std::uint8_t window_memory[];
  const auto slot = first + thread_index();
  const auto lane = threadIdx.x % Rows::kLanes;
  const auto i = slot < count ? owned[slot] : ~0u;
  const NodeId node = i != ~0u ? in.candidates[i] : 0;
  std::uint32_t record[kRecordWords] = {};
  auto pending = __ballot_sync(kFullMask, i != ~0u && status[i] != kJustified);
  const auto arrays = warp_arrays(scratch, layout, shared_windows, window_memory);
  while (pending) {
    const auto leader = static_cast<std::uint32_t>(__ffs(pending) - 1);
    pending &= pending - 1;
    const NodeId mine = __shfl_sync(kFullMask, node, leader);
    if (prove_by_window(in, layout, arrays.base, arrays.values, mine, record) == kRefuted &&
        lane == 0) {
      auto* out = records + std::size_t{atomicAdd(stored, 1u)} * kRecordWords;
      for (std::uint32_t w = 0; w <= record[0]; ++w) out[w] = record[w];
    }
  }
}

// The same for the jobs of the SAT stage that no thread has taken: job k is the candidate
// index[k], and its state is state[k].
__global__ void justify_jobs(AigView g, const std::uint32_t* level, const Word* values,
                             const Lit* representative, const NodeId* candidates,
                             const std::uint32_t* index, std::uint32_t count, std::uint32_t first,
                             std::uint32_t batch, JustifyLayout layout, std::uint8_t* scratch,
                             std::uint8_t* state) {
  const auto thread = thread_index();
  const Rows rows{scratch + std::size_t{thread / Rows::kLanes} * layout.bytes * Rows::kLanes,
                  thread % Rows::kLanes};
  for (std::uint32_t s = 0; s < layout.capacity; ++s) rows.at<NodeId>(layout.keys, s) = ~NodeId{0};
  const std::size_t items = std::size_t{count} * batch;
  for (std::size_t item = thread; item < items; item += std::size_t{gridDim.x} * blockDim.x) {
    const auto k = item % count;
    if (state[k] != kUnknown) continue;
    const NodeId node = candidates[index[k]];
    const auto attempt = first + static_cast<std::uint32_t>(item / count);
    const auto result = justify(g, level, values, layout, rows, node, representative[node], attempt);
    if (result != kUnknown) state[k] = result;
  }
}

// The candidates of `list` whose cone was too large, open again and appended to `out`.
__global__ void take_too_large(const std::uint32_t* list, std::uint32_t count,
                               std::uint8_t* status, std::uint32_t* out, OpenCounts* counts) {
  const auto k = thread_index();
  if (k >= count || status[list[k]] != kTooLarge) return;
  status[list[k]] = kUnknown;
  out[atomicAdd(&counts->open, 1u)] = list[k];
}

// The candidates of `list` still open, appended to `out`.
__global__ void compact_open(const std::uint32_t* list, std::uint32_t count,
                             const std::uint8_t* status, std::uint32_t* out, OpenCounts* counts) {
  const auto k = thread_index();
  if (k < count && status[list[k]] == kUnknown) out[atomicAdd(&counts->open, 1u)] = list[k];
}

// The candidates of the list that are still open, as (level, node) keys and their indices;
// a cone too large for justification is open again.
__global__ void collect_open(const std::uint32_t* level, const NodeId* candidates,
                             const std::uint32_t* list, std::uint32_t count, std::uint8_t* status,
                             const Lit* representative, unsigned long long* keys,
                             std::uint32_t* index, Lit* target, OpenCounts* counts) {
  const auto k = thread_index();
  if (k >= count) return;
  const auto i = list[k];
  if (status[i] == kTooLarge) {
    status[i] = kUnknown;
    atomicAdd(&counts->refuted, 1u);
  }
  if (status[i] != kUnknown) return;
  const auto at = atomicAdd(&counts->open, 1u);
  const NodeId node = candidates[i];
  keys[at] = (static_cast<unsigned long long>(level[node]) << 32) | node;
  index[at] = i;
  target[at] = representative[node];
}

// After the sort by (level, ID): the open list in that order, each with its representative.
__global__ void sorted_open(const unsigned long long* sorted_keys, const std::uint32_t* sorted_index,
                            const Lit* representative, std::uint32_t count,
                            unsigned long long* keys, std::uint32_t* index, Lit* target) {
  const auto k = thread_index();
  if (k >= count) return;
  const auto key = sorted_keys[k];
  keys[k] = key;
  index[k] = sorted_index[k];
  target[k] = representative[static_cast<NodeId>(key)];
}

// The proved candidates with their representatives, for the encoding on the host.
__global__ void list_proved(const NodeId* candidates, const Lit* representative,
                            const std::uint8_t* status, std::uint32_t count, std::uint32_t* pairs,
                            OpenCounts* counts) {
  const auto i = thread_index();
  if (i >= count || status[i] != kProved) return;
  const auto at = atomicAdd(&counts->refuted, 1u);
  pairs[2 * at] = candidates[i];
  pairs[2 * at + 1] = representative[candidates[i]];
}

// An open candidate of the list that differs from its representative in the sweep is refuted:
// every bit of the sweep is a value of the primary inputs.
__global__ void split_list(const Word* values, const NodeId* candidates, const Lit* representative,
                           const std::uint32_t* list, std::uint32_t count, std::uint8_t* state,
                           std::uint32_t* split) {
  const auto k = thread_index();
  if (k >= count || state[k] != kUnknown) return;
  const NodeId node = candidates[list[k]];
  const Lit target = representative[node];
  const Word* a = values + std::size_t{node} * kSweepWords;
  const Word* b = values + std::size_t{target >> 1} * kSweepWords;
  const Word flip = (target & 1u) ? ~Word{0} : 0;
  Word differ = 0;
  for (std::uint32_t w = 0; w < kSweepWords; ++w) differ |= a[w] ^ b[w] ^ flip;
  if (!differ) return;
  state[k] = kRefuted;
  atomicAdd(split, 1u);
}

__global__ void scatter_state(const std::uint32_t* list, std::uint32_t count,
                              const std::uint8_t* state, std::uint8_t* status) {
  const auto k = thread_index();
  if (k < count) status[list[k]] = state[k];
}

Status launched(const char* kernel) { return detail::check(cudaGetLastError(), kernel); }

// ---- packing counterexamples -------------------------------------------------------------
//
// A counterexample names only the inputs it needs, a literal per input with the value in bit
// 0: the justification, a window over inputs and the SAT model's justification each force the
// pair apart whatever the other inputs are. Counterexamples that agree on their common inputs
// can therefore share a bit position of a sweep. Each takes the first position of the current
// sweep where it agrees with every one placed there; one that fits nowhere waits for the next
// sweep. A position left empty fits everything, so the positions of a sweep fill in order
// and every sweep but the last is full. The result has the layout of `offsets` and
// `literals`: position i of the result is bit i of the simulation.
void pack_patterns(std::span<const std::uint32_t> offsets, std::span<const Lit> literals,
                   NodeId inputs, std::vector<std::uint32_t>& out_offsets,
                   std::vector<Lit>& out_literals) {
  out_offsets.assign(1, 0);
  out_literals.clear();
  const auto count = offsets.size() - 1;
  std::vector<std::uint32_t> pending(count), later;
  for (std::uint32_t i = 0; i < count; ++i) pending[i] = i;
  // Per input touched in this sweep: the positions that set it, then its values there.
  std::vector<std::uint32_t> index(inputs, ~0u), touched;
  std::vector<std::array<Word, 2 * kSweepWords>> state;
  std::vector<std::vector<Lit>> slots(kSweepPatterns);
  while (!pending.empty()) {
    std::uint32_t used = 0;
    for (const auto p : pending) {
      const auto cex = literals.subspan(offsets[p], offsets[p + 1] - offsets[p]);
      Word fits[kSweepWords];
      std::ranges::fill(fits, ~Word{0});
      for (const Lit lit : cex) {
        if (index[lit >> 1] == ~0u) continue;
        const auto& st = state[index[lit >> 1]];
        for (std::uint32_t w = 0; w < kSweepWords; ++w)
          fits[w] &= ~st[w] | ((lit & 1u) ? st[kSweepWords + w] : ~st[kSweepWords + w]);
      }
      std::uint32_t slot = kSweepPatterns;
      for (std::uint32_t w = 0; w < kSweepWords && slot == kSweepPatterns; ++w)
        if (fits[w]) slot = w * 64 + static_cast<std::uint32_t>(std::countr_zero(fits[w]));
      if (slot == kSweepPatterns) {
        later.push_back(p);
        continue;
      }
      const Word bit = Word{1} << (slot % 64);
      const auto w = slot / 64;
      for (const Lit lit : cex) {
        auto& at = index[lit >> 1];
        if (at == ~0u) {
          at = static_cast<std::uint32_t>(state.size());
          state.push_back({});
          touched.push_back(lit >> 1);
        }
        auto& st = state[at];
        if (st[w] & bit) continue;
        st[w] |= bit;
        if (lit & 1u) st[kSweepWords + w] |= bit;
        slots[slot].push_back(lit);
      }
      used = std::max(used, slot + 1);
    }
    for (std::uint32_t slot = 0; slot < used; ++slot) {
      out_literals.insert(out_literals.end(), slots[slot].begin(), slots[slot].end());
      out_offsets.push_back(static_cast<std::uint32_t>(out_literals.size()));
      slots[slot].clear();
    }
    for (const auto input : touched) index[input] = ~0u;
    touched.clear();
    state.clear();
    pending.swap(later);
    later.clear();
  }
}

// ---- packing on the device ------------------------------------------------------------
//
// The counterexamples the window proof stores are packed where they are, a sweep after the
// other as pack_patterns does, with the choice of positions made in parallel: in a wave every
// waiting counterexample picks a position of the sweep where it agrees with every one placed
// so far (see propose_positions) and claims each of its inputs there with its value. A counterexample is placed unless a lower one claims one of its
// inputs at that position with the other value; those wait for the next wave. Two placed in
// one wave therefore agree, and the lowest waiting one is always placed, so a sweep takes at
// most as many waves as it has counterexamples. One that fits no position waits for the next
// sweep.

constexpr std::uint32_t kNoSlot = ~0u;

// A word offset rounded up so that cub's scratch starts on a 256-byte boundary.
constexpr std::size_t aligned_words(std::size_t words) { return (words + 63) / 64 * 64; }

// Per input of the stored counterexamples a dense row of the sweep state: kSweepWords words
// of the positions that set the input, then as many of its values there.
__global__ void mark_pattern_inputs(const std::uint32_t* records, std::uint32_t count,
                                    std::uint32_t* row, std::uint32_t* literals) {
  const auto p = thread_index();
  if (p >= count) return;
  const auto* record = records + std::size_t{p} * kRecordWords;
  atomicAdd(literals, record[0]);
  for (std::uint32_t k = 1; k <= record[0]; ++k) row[record[k] >> 1] = 1;
}

struct PackClaims {
  unsigned long long* keys;  // (row, position) of the claim
  std::uint32_t* lowest;     // per value, the lowest claimant
  std::uint32_t mask;

  __device__ std::uint32_t* claim(std::uint32_t row, std::uint32_t slot) const {
    const unsigned long long key = (static_cast<unsigned long long>(row) << 32) | slot;
    for (auto s = static_cast<std::uint32_t>(mix(key)) & mask;; s = (s + 1) & mask) {
      const auto prior = atomicCAS(keys + s, ~0ull, key);
      if (prior == ~0ull || prior == key) return lowest + 2 * s;
    }
  }
};

// Counters of a wave: waiting for the next wave, waiting for the next sweep.
struct PackCounts {
  std::uint32_t waiting, deferred;
};

__global__ void propose_positions(const std::uint32_t* records, const std::uint32_t* waiting,
                                  std::uint32_t count, const std::uint32_t* row,
                                  const Word* state, const Word* used, PackClaims claims,
                                  std::uint32_t* slot_of, std::uint32_t* deferred,
                                  PackCounts* counts, std::uint32_t wave) {
  const auto i = thread_index();
  if (i >= count) return;
  const auto p = waiting[i];
  const auto* record = records + std::size_t{p} * kRecordWords;
  Word fits[kSweepWords];
  for (auto& w : fits) w = ~Word{0};
  for (std::uint32_t k = 1; k <= record[0]; ++k) {
    const Lit lit = record[k];
    const Word* st = state + std::size_t{row[lit >> 1]} * 2 * kSweepWords;
    for (std::uint32_t w = 0; w < kSweepWords; ++w)
      fits[w] &= ~st[w] | ((lit & 1u) ? st[kSweepWords + w] : ~st[kSweepWords + w]);
  }
  // A fitting position in use, the first from a start that depends on the record and the
  // wave, so that the waiting records spread over the sweep. Else an empty one, which fits
  // everything: one of the first as many empty positions as are in use (at least one), so
  // that the positions open about as fast as they fill and the sweep stays dense.
  const auto hash = mix((Word{p} << 32) | wave);
  const auto start = static_cast<std::uint32_t>(hash) % kSweepPatterns;
  std::uint32_t slot = kNoSlot, in_use = 0;
  for (std::uint32_t step = 0; step <= kSweepWords && slot == kNoSlot; ++step) {
    const auto w = (start / 64 + step) % kSweepWords;
    Word free = fits[w] & used[w];
    if (step == 0) free &= ~Word{0} << (start % 64);
    else if (step == kSweepWords) free &= ~(~Word{0} << (start % 64));
    if (free) slot = w * 64 + static_cast<std::uint32_t>(__ffsll(static_cast<long long>(free)) - 1);
  }
  for (std::uint32_t w = 0; w < kSweepWords; ++w) in_use += __popcll(used[w]);
  if (slot == kNoSlot && in_use < kSweepPatterns) {
    // The r-th empty position.
    auto r = static_cast<std::uint32_t>(hash >> 32) % max(in_use, 1u);
    for (std::uint32_t w = 0; w < kSweepWords && slot == kNoSlot; ++w) {
      Word empty = ~used[w];
      const auto n = static_cast<std::uint32_t>(__popcll(empty));
      if (r >= n) {
        r -= n;
        continue;
      }
      for (; r; --r) empty &= empty - 1;
      slot = w * 64 + static_cast<std::uint32_t>(__ffsll(static_cast<long long>(empty)) - 1);
    }
  }
  slot_of[p] = slot;
  if (slot == kNoSlot) {
    deferred[atomicAdd(&counts->deferred, 1u)] = p;
    return;
  }
  for (std::uint32_t k = 1; k <= record[0]; ++k) {
    const Lit lit = record[k];
    atomicMin(claims.claim(row[lit >> 1], slot) + (lit & 1u), p);
  }
}

__global__ void place_patterns(const std::uint32_t* records, const std::uint32_t* waiting,
                               std::uint32_t count, const std::uint32_t* row, Word* state,
                               Word* used,
                               PackClaims claims, const std::uint32_t* slot_of,
                               std::uint32_t* position, std::uint32_t base,
                               std::uint32_t* next, PackCounts* counts) {
  const auto i = thread_index();
  if (i >= count) return;
  const auto p = waiting[i];
  const auto slot = slot_of[p];
  if (slot == kNoSlot) return;
  const auto* record = records + std::size_t{p} * kRecordWords;
  for (std::uint32_t k = 1; k <= record[0]; ++k) {
    const Lit lit = record[k];
    if (claims.claim(row[lit >> 1], slot)[(lit & 1u) ^ 1u] < p) {
      next[atomicAdd(&counts->waiting, 1u)] = p;
      return;
    }
  }
  position[p] = base + slot;
  const Word bit = Word{1} << (slot % 64);
  atomicOr(used + slot / 64, bit);
  for (std::uint32_t k = 1; k <= record[0]; ++k) {
    const Lit lit = record[k];
    Word* st = state + std::size_t{row[lit >> 1]} * 2 * kSweepWords;
    atomicOr(st + slot / 64, bit);
    if (lit & 1u) atomicOr(st + kSweepWords + slot / 64, bit);
  }
}

// A sweep can leave positions between the used ones empty; `dense` numbers the used ones of
// all sweeps in order, so the positions are at most the records.
__global__ void densify_positions(std::uint32_t count, const std::uint32_t* dense,
                                  std::uint32_t* position) {
  const auto p = thread_index();
  if (p < count) position[p] = dense[position[p]];
}

__global__ void count_position_literals(const std::uint32_t* records, std::uint32_t count,
                                        const std::uint32_t* position, std::uint32_t* sizes) {
  const auto p = thread_index();
  if (p < count) atomicAdd(sizes + position[p], records[std::size_t{p} * kRecordWords]);
}

// `offsets` holds the exclusive scan of the sizes; `fill` starts at zero.
__global__ void write_position_literals(const std::uint32_t* records, std::uint32_t count,
                                        const std::uint32_t* position,
                                        const std::uint32_t* offsets, std::uint32_t* fill,
                                        std::uint32_t* literals) {
  const auto p = thread_index();
  if (p >= count) return;
  const auto* record = records + std::size_t{p} * kRecordWords;
  const auto at = offsets[position[p]] + atomicAdd(fill + position[p], record[0]);
  for (std::uint32_t k = 0; k < record[0]; ++k) literals[at + k] = record[1 + k];
}

// Packs the `count` stored records into `out` in the layout upload_sat gives: the offsets of
// `positions` patterns, then their literals. `rows` and `state` are scratch.
Status pack_on_device(const std::uint32_t* records, std::uint32_t count, NodeId inputs,
                      detail::WordBuffer& rows, detail::WordBuffer& state, detail::WordBuffer& out,
                      std::uint32_t& positions) {
  positions = 0;
  if (!count) return {};
  std::size_t scan_bytes = 0;
  auto* none = static_cast<std::uint32_t*>(nullptr);
  const std::size_t scanned = std::max<std::size_t>(std::size_t{inputs}, count) + 1;
  if (auto status = detail::check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, none, none,
                                                                scanned),
                                  "size pattern scan");
      !status) return status;
  // The row of each input, two counters (literals, rows), then cub's scratch on a 256-byte
  // boundary.
  const std::size_t temp_at = aligned_words(std::size_t{inputs} + 1 + 2);
  if (auto status = rows.reserve(temp_at + (scan_bytes + 3) / 4); !status) return status;
  auto* row = rows.data();
  auto* totals = row + inputs + 1;
  auto* temp = rows.data() + temp_at;
  if (auto status = detail::check(cudaMemsetAsync(row, 0, (std::size_t{inputs} + 3) * 4),
                                  "clear pattern rows"); !status) return status;
  mark_pattern_inputs<<<blocks(count), kBlockSize>>>(records, count, row, totals);
  if (auto status = launched("mark_pattern_inputs"); !status) return status;
  if (auto status = detail::check(cub::DeviceScan::ExclusiveSum(temp, scan_bytes, row, row,
                                                                std::size_t{inputs} + 1),
                                  "scan pattern rows");
      !status) return status;
  if (auto status = detail::check(cudaMemcpyAsync(totals + 1, row + inputs, 4,
                                                  cudaMemcpyDeviceToDevice), "count pattern rows");
      !status) return status;
  std::uint32_t literal_rows[2] = {};
  if (auto status = detail::copy_and_wait(literal_rows, totals, sizeof(literal_rows),
                                          cudaMemcpyDeviceToHost, nullptr); !status) return status;
  const auto [literals, used_rows] = literal_rows;
  const std::size_t capacity = std::bit_ceil(std::max<std::size_t>(2 * std::size_t{literals}, 2));
  const std::size_t state_words = std::size_t{used_rows} * 2 * kSweepWords * 2;
  // State, claim keys, lowest claimants, two waiting lists, the deferred list, the position
  // per record (a sweep's slot while it waits), the position per record, the counters.
  if (auto status = state.reserve(2 * kSweepWords + state_words + 4 * capacity +
                                  5 * std::size_t{count} + 2 + 4);
      !status) return status;
  // The positions in use, then the state.
  auto* used = reinterpret_cast<Word*>(state.data());
  auto* words = state.data() + 2 * kSweepWords;
  auto* bits = reinterpret_cast<Word*>(words);
  const PackClaims claims{reinterpret_cast<unsigned long long*>(words + state_words),
                          words + state_words + 2 * capacity,
                          static_cast<std::uint32_t>(capacity - 1)};
  std::uint32_t* waiting = claims.lowest + 2 * capacity;
  std::uint32_t* next = waiting + count;
  std::uint32_t* deferred = next + count;
  std::uint32_t* slot_of = deferred + count;      // count + 1
  std::uint32_t* position = slot_of + count + 1;  // count + 1
  auto* counts = reinterpret_cast<PackCounts*>(position + count + 1);
  if (auto status = detail::check(cudaMemsetAsync(counts, 0, sizeof(PackCounts)),
                                  "clear pattern counts"); !status) return status;
  // Every record waits at first, in index order.
  {
    std::vector<std::uint32_t> all(count);
    for (std::uint32_t p = 0; p < count; ++p) all[p] = p;
    if (auto status = detail::copy_and_wait(waiting, all.data(), count * 4,
                                            cudaMemcpyHostToDevice, nullptr); !status)
      return status;
  }
  // Per sweep the positions in use; a record's position is its sweep times kSweepPatterns
  // plus its slot until the sweeps are done.
  std::vector<Word> sweep_used;
  std::uint32_t pending = count, base = 0, wave_number = 0;
  while (pending) {
    const auto sweep_base = static_cast<std::uint32_t>(sweep_used.size() / kSweepWords) *
                            kSweepPatterns;
    if (auto status = detail::check(cudaMemsetAsync(used, 0, (2 * kSweepWords + state_words) * 4),
                                    "clear sweep state");
        !status) return status;
    PackCounts now{};
    for (std::uint32_t wave = pending; wave;) {
      if (auto status = detail::check(cudaMemsetAsync(claims.keys, 0xff, 4 * capacity * 4),
                                      "clear pattern claims"); !status) return status;
      if (auto status = detail::check(cudaMemsetAsync(counts, 0, 2 * sizeof(std::uint32_t)),
                                      "clear pattern counts"); !status) return status;
      propose_positions<<<blocks(wave), kBlockSize>>>(records, waiting, wave, row, bits, used, claims,
                                                      slot_of, deferred + now.deferred, counts,
                                                      wave_number++);
      if (auto status = launched("propose_positions"); !status) return status;
      place_patterns<<<blocks(wave), kBlockSize>>>(records, waiting, wave, row, bits, used, claims,
                                                   slot_of, position, sweep_base, next, counts);
      if (auto status = launched("place_patterns"); !status) return status;
      PackCounts got{};
      if (auto status = detail::copy_and_wait(&got, counts, sizeof(got), cudaMemcpyDeviceToHost,
                                              nullptr); !status) return status;
      now.deferred += got.deferred;
      wave = got.waiting;
      std::swap(waiting, next);
    }
    sweep_used.resize(sweep_used.size() + kSweepWords);
    if (auto status = detail::copy_and_wait(sweep_used.data() + sweep_used.size() - kSweepWords,
                                            used, kSweepWords * sizeof(Word),
                                            cudaMemcpyDeviceToHost, nullptr); !status)
      return status;
    // The deferred ones start the next sweep. The waiting lists swap roles with it.
    std::swap(waiting, deferred);
    pending = now.deferred;
  }
  {
    // Every used position holds a record, so `base` ends at most `count`.
    std::vector<std::uint32_t> dense(sweep_used.size() * 64, kNoSlot);
    for (std::size_t slot = 0; slot < dense.size(); ++slot)
      if ((sweep_used[slot / 64] >> (slot % 64)) & 1u) dense[slot] = base++;
    detail::WordBuffer table;
    if (auto status = table.reserve(dense.size()); !status) return status;
    if (auto status = detail::copy_and_wait(table.data(), dense.data(), dense.size() * 4,
                                            cudaMemcpyHostToDevice, nullptr); !status)
      return status;
    densify_positions<<<blocks(count), kBlockSize>>>(count, table.data(), position);
    if (auto status = launched("densify_positions"); !status) return status;
    if (auto status = table.discard(); !status) return status;
  }
  positions = base;
  // The literals of each position, gathered; `slot_of` takes the sizes, `next` the fill.
  auto* sizes = slot_of;
  auto* fill = next;
  if (auto status = detail::check(cudaMemsetAsync(sizes, 0, (std::size_t{positions} + 1) * 4),
                                  "clear position sizes"); !status) return status;
  if (auto status = detail::check(cudaMemsetAsync(fill, 0, std::size_t{positions} * 4),
                                  "clear position fill"); !status) return status;
  count_position_literals<<<blocks(count), kBlockSize>>>(records, count, position, sizes);
  if (auto status = launched("count_position_literals"); !status) return status;
  if (auto status = out.reserve(std::size_t{positions} + 1 + literals); !status) return status;
  if (auto status = detail::check(cub::DeviceScan::ExclusiveSum(temp, scan_bytes, sizes,
                                                                out.data(),
                                                                std::size_t{positions} + 1),
                                  "scan position sizes");
      !status) return status;
  write_position_literals<<<blocks(count), kBlockSize>>>(records, count, position, out.data(),
                                                         fill, out.data() + positions + 1);
  if (auto status = launched("write_position_literals"); !status) return status;
  // The scratch goes at once: the proof's working arrays are still held.
  if (auto status = rows.discard(); !status) return status;
  return state.discard();
}

// ---- signatures across a commit -------------------------------------------------------
//
// A merge changes no node's function, so a node's signature still describes the node it
// becomes. The image of every old node in the new graph follows the commit's rules: an input
// is itself, a merged node is the image of its representative, any other AND is the AND of
// its fanins' images, simplified as the commit simplifies it and looked up in the new graph.
// An old node without an image (removed as dead) passes nothing on.

constexpr Word kNoSignature = ~Word{0};

struct Transfer {
  AigView from, to;
  const std::uint32_t* winner_by_root;  // record index + 1 of a merged node, else 0
  const ReplacementRecord* records;
  Lit* image;  // per old node
  Word* keys;  // the new ANDs by fanins
  NodeId* values;
  std::size_t mask;
  const Word* old_signatures;
  Word* new_signatures;
};

__device__ std::size_t transfer_slot(Word key, std::size_t mask) { return mix(key) & mask; }

__global__ void hash_new_ands(Transfer t) {
  const NodeId node = t.to.first_and + thread_index();
  if (node >= t.to.node_count) return;
  const Lit a = t.to.fanin0[node], b = t.to.fanin1[node];
  const Word key = (Word{min(a, b)} << 32) | max(a, b);
  for (auto s = transfer_slot(key, t.mask);; s = (s + 1) & t.mask) {
    const Word prior = atomicCAS(t.keys + s, kEmptyKey, key);
    if (prior == kEmptyKey || prior == key) {
      t.values[s] = node;
      return;
    }
  }
}

__global__ void transfer_inputs(Transfer t) {
  const NodeId node = thread_index();
  if (node >= t.from.first_and) return;
  t.image[node] = node << 1;
  t.new_signatures[node] = t.old_signatures[node];
}

// Unmerged ANDs first, then merged ones: a representative can share its node's level.
__device__ void transfer_node(Transfer t, NodeId node, bool merged) {
  const auto winner = t.winner_by_root[node];
  if ((winner != 0) != merged) return;
  const auto image = [&](Lit lit) {
    const Lit at = t.image[lit >> 1];
    return at == kLitInvalid ? at : at ^ (lit & 1u);
  };
  Lit out = kLitInvalid;
  if (winner) {
    out = image(t.records[winner - 1].output);
  } else {
    const Lit x = image(t.from.fanin0[node]), y = image(t.from.fanin1[node]);
    if (x != kLitInvalid && y != kLitInvalid) {
      const Lit a = min(x, y), c = max(x, y);
      if (a == 0 || (a ^ 1u) == c) {
        out = 0;
      } else if (a == 1 || a == c) {
        out = c;
      } else {
        const Word key = (Word{a} << 32) | c;
        for (auto s = transfer_slot(key, t.mask);; s = (s + 1) & t.mask) {
          const Word k = t.keys[s];
          if (k == kEmptyKey) break;
          if (k == key) {
            out = t.values[s] << 1;
            break;
          }
        }
      }
    }
  }
  t.image[node] = out;
  if (out != kLitInvalid && (out >> 1) >= t.to.first_and)
    t.new_signatures[out >> 1] = t.old_signatures[node] ^ (out & 1u);
}

__global__ void transfer_level(Transfer t, const NodeId* nodes, std::uint32_t count, bool merged) {
  const auto i = thread_index();
  if (i < count) transfer_node(t, nodes[i], merged);
}

__global__ void transfer_narrow(Transfer t, const NodeId* nodes, const std::uint32_t* level_end,
                                std::uint32_t first, std::uint32_t last) {
  for (auto level = first; level < last; ++level) {
    const auto i = level_end[level - 1] + threadIdx.x;
    for (const bool merged : {false, true}) {
      if (i < level_end[level]) transfer_node(t, nodes[i], merged);
      __syncthreads();
    }
  }
}

__global__ void gather_images(const Lit* image, const NodeId* nodes, std::uint32_t count, Lit* out) {
  const auto i = thread_index();
  if (i < count) out[i] = image[nodes[i]];
}

__global__ void count_missing(Transfer t, std::uint32_t* missing) {
  const NodeId node = t.to.first_and + thread_index();
  if (node < t.to.node_count && t.new_signatures[node] == kNoSignature) atomicAdd(missing, 1u);
}

// Carries the signatures of `from` over to `to`, the graph its fraig commit built, through the
// image of every old node (see Transfer). `selection` holds the commit's merges. Returns
// in `complete` whether every AND of `to` received a signature; the signatures are in `out`.
// `level_end`, `by_level` and `device_level_end` are the level schedule of `from`.
Status transfer_signatures(AigView g, const std::vector<std::uint32_t>& level_end,
                           const NodeId* by_level, const std::uint32_t* device_level_end,
                           AigView to, std::uint32_t* selection, const Word* signatures,
                           detail::WordBuffer& out, detail::WordBuffer& scratch, bool& complete,
                           std::vector<detail::Fraig::OpenPair>& pairs) {
  constexpr auto word_ratio = sizeof(Word) / sizeof(std::uint32_t);
  const auto new_ands = to.node_count - to.first_and;
  const std::size_t capacity = std::bit_ceil(2 * std::size_t{new_ands} + 2);
  // The images, the keys, the values, the count of ANDs left without a signature, then the
  // nodes of the open pairs and their images.
  if (auto status = out.reserve_released(std::size_t{to.node_count} * word_ratio); !status)
    return status;
  if (auto status = scratch.reserve_released(std::size_t{g.node_count} + 3 * capacity + 2 +
                                             4 * pairs.size());
      !status) return status;
  auto* image = scratch.data();
  auto* keys = reinterpret_cast<Word*>(image + g.node_count + (g.node_count % 2));
  auto* values = reinterpret_cast<NodeId*>(keys + capacity);
  auto* missing = values + capacity;
  Transfer t{g, to, selection, reinterpret_cast<const ReplacementRecord*>(selection + g.node_count + 1),
             image, keys, values, capacity - 1, signatures, reinterpret_cast<Word*>(out.data())};
  const std::tuple<void*, std::size_t, int> clears[] = {
      {keys, capacity * sizeof(Word), 0xff},
      {t.new_signatures, std::size_t{to.node_count} * sizeof(Word), 0xff},
      {missing, sizeof(*missing), 0}};
  for (const auto& [at, bytes, value] : clears) {
    if (auto status = detail::check(cudaMemsetAsync(at, value, bytes), "clear signature transfer");
        !status) return status;
  }
  if (new_ands) hash_new_ands<<<blocks(new_ands), kBlockSize>>>(t);
  transfer_inputs<<<blocks(g.first_and), kBlockSize>>>(t);
  for (std::uint32_t level = 1; level < level_end.size();) {
    const auto width = level_end[level] - level_end[level - 1];
    if (width > kBlockSize) {
      for (const bool merged : {false, true})
        transfer_level<<<blocks(width), kBlockSize>>>(t, by_level + level_end[level - 1],
                                                      width, merged);
      ++level;
      continue;
    }
    auto last = level + 1;
    while (last < level_end.size() && level_end[last] - level_end[last - 1] <= kBlockSize) ++last;
    transfer_narrow<<<1, kBlockSize>>>(t, by_level, device_level_end, level, last);
    level = last;
  }
  if (new_ands) count_missing<<<blocks(new_ands), kBlockSize>>>(t, missing);
  std::uint32_t left = 0;
  if (auto status = detail::copy_and_wait(&left, missing, sizeof(left), cudaMemcpyDeviceToHost, nullptr);
      !status) return status;
  complete = left == 0;
  if (pairs.empty()) return {};
  // The pairs, as the images of their two nodes. One whose node is no longer an AND of its
  // own, or now shares its representative's node, is dropped.
  std::vector<NodeId> old_nodes(2 * pairs.size());
  for (std::size_t k = 0; k < pairs.size(); ++k) {
    old_nodes[2 * k] = pairs[k].node;
    old_nodes[2 * k + 1] = lit_id(pairs[k].representative);
  }
  auto* listed = missing + 1;
  if (auto status = detail::check(cudaMemcpyAsync(listed, old_nodes.data(), old_nodes.size() * 4,
                                                  cudaMemcpyHostToDevice), "copy open pairs");
      !status) return status;
  const auto count = static_cast<std::uint32_t>(old_nodes.size());
  gather_images<<<blocks(count), kBlockSize>>>(image, listed, count, listed + count);
  if (auto status = detail::check(cudaGetLastError(), "gather_images"); !status) return status;
  std::vector<Lit> images(count);
  if (auto status = detail::copy_and_wait(images.data(), listed + count, count * 4,
                                          cudaMemcpyDeviceToHost, nullptr); !status) return status;
  std::size_t kept = 0;
  for (std::size_t k = 0; k < pairs.size(); ++k) {
    const Lit node = images[2 * k], rep = images[2 * k + 1];
    if (node == kLitInvalid || rep == kLitInvalid || (node >> 1) < to.first_and ||
        (node >> 1) == (rep >> 1)) continue;
    pairs[kept++] = {node >> 1, rep ^ (pairs[k].representative & 1u) ^ (node & 1u),
                     pairs[k].over_budget};
  }
  pairs.resize(kept);
  return {};
}

}  // namespace

void RewriteEngine::FraigDeleter::operator()(detail::Fraig* work) const { delete work; }

Result<Snapshot> RewriteEngine::fraig(const Aig* input, std::uint32_t max_depth,
                                      const FraigOptions& options,
                                      std::vector<FraigStats>* profile) {
  if (profile) profile->clear();
  if (options.max_leaves < kFraigMinLeaves || options.max_leaves > kFraigMaxLeaves ||
      options.max_window < kFraigMinWindow || options.max_window > kFraigMaxWindow ||
      options.words < 1 || options.words > kFraigMaxWords) {
    return std::unexpected(Error{ErrorCode::kUnsupported,
        "fraig requires 2 <= K <= 16, 1 <= N <= 1024 and 1 <= W <= 4096"});
  }
  return tracked([&] {
    auto result =
        with_memory_retry([&]() { return fraig_impl(input, max_depth, options, profile); });
    // The buffers of the pass do not outlive it, whether it succeeded or not.
    if (fraig_) static_cast<void>(fraig_->discard());
    return result;
  });
}

Status RewriteEngine::fraig_round(DeviceAig& graph, const FraigOptions& options,
                                  FraigStats& stats, bool timed) {
  auto& work = *fraig_;
  const auto g = graph.view();
  const auto a = analysis_.view();
  const std::size_t nodes = g.node_count;
  // The pairs the last round left open; this round lists its own.
  const auto known_open = std::move(work.open_pairs);
  work.open_pairs.clear();
  const auto ands = g.node_count - g.first_and;
  constexpr auto word_ratio = sizeof(Word) / sizeof(std::uint32_t);
  auto phase = Clock::now();
  const auto lap = [&](std::uint64_t& out, const char* what) -> Status {
    if (!timed) return {};
    if (auto status = detail::check(cudaStreamSynchronize(nullptr), what); !status) return status;
    out = ns_since(phase);
    phase = Clock::now();
    return {};
  };

  // ---- simulate: random words, then the stored counterexamples.
  if (auto status = prepare_schedule(graph, analysis_); !status) return status;
  // The simulation words, then the class table, then the commit: each is done before the
  // next begins, so all three use the candidate buffer the other passes keep between runs.
  auto& shared = evaluator_.results_;
  if (auto status = shared.reserve_released(nodes * kSweepWords * word_ratio); !status)
    return status;
  if (auto status = work.signatures.reserve_released(nodes * word_ratio); !status) return status;
  Simulation sim{reinterpret_cast<Word*>(shared.data()),
                 reinterpret_cast<Word*>(work.signatures.data()), 0};
  const auto random_sweeps = (options.words + kSweepWords - 1) / kSweepWords;
  const auto random_words = random_sweeps * kSweepWords;
  const auto& level_end = graph.level_begin_;
  const auto simulate_ands = [&](Simulation s) {
    for (std::uint32_t level = 1; level < level_end.size();) {
      const auto width = level_end[level] - level_end[level - 1];
      if (width > kBlockSize) {
        simulate_level<<<blocks(width), kBlockSize>>>(
            g, graph.and_by_level_ + level_end[level - 1], width, s);
        ++level;
        continue;
      }
      auto last = level + 1;
      while (last < level_end.size() && level_end[last] - level_end[last - 1] <= kBlockSize)
        ++last;
      simulate_narrow<<<1, kBlockSize>>>(g, graph.and_by_level_, graph.device_level_begin_,
                                        level, last, s);
      level = last;
    }
    return launched("simulate");
  };
  // Uploads the SAT counterexamples that `offsets` delimits in `literals`: the offsets,
  // rebased to the first, then the literals.
  const auto upload_sat = [&](std::span<const std::uint32_t> offsets,
                              std::span<const Lit> literals) -> Status {
    std::vector<std::uint32_t> host(offsets.size() + (offsets.back() - offsets.front()));
    for (std::size_t i = 0; i < offsets.size(); ++i) host[i] = offsets[i] - offsets.front();
    std::copy(literals.begin() + offsets.front(), literals.begin() + offsets.back(),
              host.begin() + offsets.size());
    if (auto status = work.sat_patterns.reserve(host.size()); !status) return status;
    return detail::copy_and_wait(work.sat_patterns.data(), host.data(),
                                 host.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                                 nullptr);
  };
  // Every sweep of the command has its own number and is folded into the signatures. With
  // signatures carried over from the round before, only the counterexamples stored and not
  // folded yet are simulated; otherwise the random words as well, from sweep 0, which sets
  // the phase bit. The counterexamples are packed first (pack_patterns).
  if (work.sat_offsets.size() > 1) {
    std::vector<std::uint32_t> offsets;
    std::vector<Lit> literals;
    pack_patterns(work.sat_offsets, work.sat_literals, g.first_and, offsets, literals);
    work.sat_offsets.swap(offsets);
    work.sat_literals.swap(literals);
  }
  const auto sat_stored = static_cast<std::uint32_t>(work.sat_offsets.size() - 1);
  const auto sat_sweeps = (sat_stored + kSweepPatterns - 1) / kSweepPatterns;
  const auto first_random = work.signatures_valid ? random_sweeps : 0u;
  if (!work.signatures_valid) work.next_sweep = 0;
  if (sat_stored) {
    if (auto status = upload_sat(work.sat_offsets, work.sat_literals); !status) return status;
  }
  for (std::uint32_t sweep = first_random; sweep < random_sweeps + sat_sweeps; ++sweep) {
    sim.sweep = work.next_sweep++;
    fill_inputs<<<blocks(g.first_and), kBlockSize>>>(g.first_and, sim, random_words);
    if (sweep >= random_sweeps) {
      const auto begin = (sweep - random_sweeps) * kSweepPatterns;
      const auto count = std::min(kSweepPatterns, sat_stored - begin);
      const auto* offsets = work.sat_patterns.data() + begin;
      apply_sat_patterns<<<blocks(count), kBlockSize>>>(sim, offsets,
                                                        work.sat_patterns.data() + sat_stored + 1,
                                                        count);
    }
    fold_inputs<<<blocks(g.first_and), kBlockSize>>>(g.first_and, sim);
    if (auto status = simulate_ands(sim); !status) return status;
  }
  // Every stored counterexample is folded in now; the store keeps this round's.
  work.signatures_valid = true;
  work.sat_offsets.assign(1, 0);
  work.sat_literals.clear();
  if (auto status = lap(stats.simulate_ns, "GPU simulation"); !status) return status;

  // ---- classes. The table takes the place of the simulation words: two words per entry
  // and two entries per node are half of what the words used.
  const std::size_t capacity = 2 * nodes;
  static_assert(kSweepWords >= 4);
  ClassTable table{reinterpret_cast<Word*>(shared.data()),
                   reinterpret_cast<Word*>(shared.data()) + capacity, capacity};
  if (auto status = detail::check(
          cudaMemsetAsync(table.keys, 0xff, 2 * capacity * sizeof(Word)), "clear class table");
      !status) return status;
  insert_classes<<<blocks(g.node_count), kBlockSize>>>(table, sim.signatures, a.level,
                                                      g.node_count);
  if (auto status = work.representative.reserve_released(nodes); !status) return status;
  if (auto status = work.scan.reserve_released(std::size_t{ands} + 1); !status) return status;
  auto* representative = work.representative.data();
  auto* position = work.scan.data();
  find_representatives<<<blocks(ands + 1), kBlockSize>>>(g, table, sim.signatures,
                                                        representative, position);
  if (auto status = launched("find_representatives"); !status) return status;
  std::size_t scan_bytes = 0;
  const auto scan = [&](void* temp) {
    return detail::check(cub::DeviceScan::ExclusiveSum(temp, scan_bytes, position, position,
                                                       ands + 1), "list fraig candidates");
  };
  if (auto status = scan(nullptr); !status) return status;
  if (auto status = scan_scratch_.reserve((scan_bytes + 3) / 4); !status) return status;
  if (auto status = scan(scan_scratch_.data()); !status) return status;
  std::uint32_t candidates = 0;
  if (auto status = detail::copy_and_wait(&candidates, position + ands, sizeof(candidates),
                                          cudaMemcpyDeviceToHost, nullptr); !status) return status;
  stats.candidates = candidates;
  evaluator_.selected_view_ = {};
  if (!candidates) return lap(stats.classes_ns, "GPU classes");
  if (auto status = work.candidates.reserve_released(candidates); !status) return status;
  list_candidates<<<blocks(ands), kBlockSize>>>(g, representative, position,
                                               work.candidates.data());
  if (auto status = launched("list_candidates"); !status) return status;
  if (auto status = lap(stats.classes_ns, "GPU classes"); !status) return status;

  // ---- proof. Another method would take the candidates this one leaves kUnknown, write
  // kProved or kRefuted over their status, and nothing after this block would change.
  int device = 0, processors = 0;
  if (auto status = detail::check(cudaGetDevice(&device), "cudaGetDevice"); !status) return status;
  if (auto status = detail::check(
          cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device),
          "cudaDeviceGetAttribute"); !status) return status;
  const auto layout = Layout::make(options.max_leaves, options.max_window);
  const auto threads = std::min(static_cast<std::uint32_t>(processors) * kProofBlocksPerProcessor *
                                    kBlockSize, blocks(candidates) * kBlockSize);
  // The window kernels work a window per warp. A block has as many warps as shared memory
  // holds windows, up to 32; without room for one, the windows stay in the warps' rows in
  // global memory and a block has kBlockSize threads.
  int shared_limit = 0;
  if (auto status = detail::check(
          cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
          "cudaDeviceGetAttribute"); !status) return status;
  const bool shared_windows = layout.window_bytes <= static_cast<std::uint32_t>(shared_limit);
  std::uint32_t window_warps =
      shared_windows ? std::min(32u, static_cast<std::uint32_t>(shared_limit) / layout.window_bytes)
                     : kBlockSize / Rows::kLanes;
  std::size_t window_shared = 0;
  int window_blocks = 0;  // per multiprocessor
  for (;; --window_warps) {
    window_shared = shared_windows ? std::size_t{window_warps} * layout.window_bytes : 0;
    int proving = 0, recording = 0;
    for (const void* kernel : {reinterpret_cast<const void*>(prove_candidates),
                               reinterpret_cast<const void*>(record_windows)})
      if (auto status = detail::check(
              cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(window_shared)),
              "cudaFuncSetAttribute"); !status) return status;
    if (auto status = detail::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                                        &proving, prove_candidates, window_warps * Rows::kLanes,
                                        window_shared),
                                    "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
        !status) return status;
    if (auto status = detail::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                                        &recording, record_windows, window_warps * Rows::kLanes,
                                        window_shared),
                                    "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
        !status) return status;
    window_blocks = std::min(proving, recording);
    if (window_blocks > 0 || window_warps == 1) break;
  }
  if (window_blocks == 0)
    return std::unexpected(std::string("fraig: no block of the window proof fits a multiprocessor"));
  const std::uint32_t window_block_threads = window_warps * Rows::kLanes;
  const std::uint32_t window_threads =
      static_cast<std::uint32_t>(processors * window_blocks) * window_block_threads;
  const auto justify_layout = JustifyLayout::make(layout.justify_capacity);
  const auto large_threads = threads / kLargeJustifyScale / kBlockSize * kBlockSize;
  const auto large_layout = JustifyLayout::make(layout.justify_capacity * kLargeJustifyScale);
  const auto justify_bytes = std::max(std::size_t{threads} * justify_layout.bytes,
                                      std::size_t{large_threads} * large_layout.bytes);
  // Each kernel's threads take rows of their own layout from one arena, sized by the threads
  // the work at hand launches. The window kernels keep only their truth tables there when the
  // windows fit in shared memory.
  auto proof_layout = layout;
  proof_layout.bytes = (shared_windows ? 0 : layout.window_bytes) + layout.cone * sizeof(Word);
  std::uint8_t* scratch = nullptr;
  const auto reserve_scratch = [&](std::size_t bytes) -> Status {
    if (auto status = evaluator_.kernel_scratch_.reserve_released(
            (bytes + sizeof(std::uint32_t) - 1) / sizeof(std::uint32_t));
        !status) return status;
    scratch = reinterpret_cast<std::uint8_t*>(evaluator_.kernel_scratch_.data());
    return {};
  };
  if (auto status = reserve_scratch(justify_bytes); !status)
    return status;
  if (auto status = work.status.reserve_released((std::size_t{candidates} + 3) / 4); !status)
    return status;
  auto* proof_status = reinterpret_cast<std::uint8_t*>(work.status.data());
  // Candidate i competes for pattern slot i % owner_count, so slots past the candidates stay
  // empty and are not kept.
  const auto owner_count = std::min(candidates, kRoundPatterns);
  // The counters, then the pattern owners, then the open counts and the owner count.
  constexpr std::size_t count_words = sizeof(ProofCounts) / sizeof(std::uint32_t) + 3;
  static_assert(sizeof(OpenCounts) <= 3 * sizeof(std::uint32_t));
  if (auto status = work.owners.reserve(count_words + owner_count + 4); !status) return status;
  auto* counts = reinterpret_cast<ProofCounts*>(work.owners.data());
  auto* stored = work.owners.data() + count_words - 3;
  auto* merged = stored + 1;
  auto* split = stored + 2;
  auto* owners = work.owners.data() + count_words;
  auto* owned_count = owners + owner_count + 3;
  if (auto status = detail::check(cudaMemsetAsync(counts, 0, count_words * sizeof(std::uint32_t)),
                                  "clear proof counters"); !status) return status;
  if (auto status = detail::check(
          cudaMemsetAsync(owners, 0xff, owner_count * sizeof(std::uint32_t)),
          "clear pattern owners"); !status) return status;
  // Few enough inputs for a window are a cut of every pair.
  const auto inputs = g.first_and - 1;
  const bool enumerate = options.conflicts && inputs <= options.max_leaves;
  const ProofInput proof{g, a.level, representative, work.candidates.data(), candidates,
                         enumerate};
  // ---- refutation first: one sweep of new random patterns, then one justification attempt
  // per candidate. Only the candidates both leave open go to the window proof.
  auto* pre_counts = reinterpret_cast<OpenCounts*>(owners + owner_count);
  if (auto status = detail::check(cudaMemsetAsync(proof_status, 0, candidates), "clear status");
      !status) return status;
  {
    Simulation s{reinterpret_cast<Word*>(shared.data()),
                 reinterpret_cast<Word*>(work.signatures.data()), work.next_sweep++};
    fill_inputs<<<blocks(g.first_and), kBlockSize>>>(g.first_and, s, random_words);
    fold_inputs<<<blocks(g.first_and), kBlockSize>>>(g.first_and, s);
    if (auto status = simulate_ands(s); !status) return status;
    split_open<<<blocks(candidates), kBlockSize>>>(s.values, work.candidates.data(), representative,
                                                   candidates, proof_status, split);
    if (auto status = detail::check(cudaMemsetAsync(pre_counts, 0, sizeof(OpenCounts)), "clear open counts");
        !status) return status;
    justify_first<<<blocks(threads), kBlockSize>>>(
        g, a.level, s.values, representative, work.candidates.data(), candidates, justify_layout,
        scratch, proof_status, owners, owner_count, &pre_counts->next);
    if (auto status = launched("justify_first"); !status) return status;
  }
  if (auto status = detail::check(cudaMemsetAsync(pre_counts, 0, sizeof(OpenCounts)), "clear open counts");
      !status) return status;
  list_unsettled<<<blocks(candidates), kBlockSize>>>(proof_status, candidates, work.scan.data(), pre_counts);
  // `split` counts the separations after the window proof; the sweep above is in pre_refuted.
  if (auto status = detail::check(cudaMemsetAsync(split, 0, sizeof(*split)), "clear split count");
      !status) return status;
  OpenCounts pre{};
  if (auto status = detail::copy_and_wait(&pre, pre_counts, sizeof(pre), cudaMemcpyDeviceToHost, nullptr);
      !status) return status;
  const std::uint32_t pre_refuted = candidates - pre.open;
  if (auto status = lap(stats.pre_ns, "GPU refutation"); !status) return status;
  const auto proof_blocks = std::max(1u, std::min(window_threads / window_block_threads,
                                                   (pre.open + window_warps - 1) / window_warps));
  if (auto status = reserve_scratch(std::max(justify_bytes,
                                             std::size_t{proof_blocks} * window_block_threads *
                                                 proof_layout.bytes));
      !status) return status;
  prove_candidates<<<proof_blocks, window_block_threads, window_shared>>>(
      proof, proof_layout, scratch, shared_windows, proof_status, counts, owners, owner_count,
      work.scan.data(), pre.open);
  if (auto status = launched("prove_candidates"); !status) return status;
  // The owners of pattern slots, listed where the open candidates were; the patterns take one
  // record per owner.
  if (auto status = detail::check(cudaMemsetAsync(owned_count, 0, sizeof(*owned_count)),
                                  "clear owner count"); !status) return status;
  list_owned<<<blocks(owner_count), kBlockSize>>>(owners, owner_count, work.scan.data(), owned_count);
  if (auto status = launched("list_owned"); !status) return status;
  std::uint32_t owned = 0;
  if (auto status = detail::copy_and_wait(&owned, owned_count, sizeof(owned), cudaMemcpyDeviceToHost,
                                          nullptr); !status) return status;
  if (owned) {
    if (auto status = work.patterns.reserve(std::size_t{owned} * kRecordWords); !status)
      return status;
    // Each listed owner borrows the rows of one thread of the window kernels, so the owners go
    // in runs of at most `window_threads`.
    const auto run_threads = std::min(
        window_threads, (owned + window_block_threads - 1) / window_block_threads * window_block_threads);
    if (auto status = reserve_scratch(std::max({justify_bytes,
                                                std::size_t{proof_blocks} * window_block_threads *
                                                    proof_layout.bytes,
                                                std::size_t{run_threads} * proof_layout.bytes}));
        !status) return status;
    const auto justify_threads = std::min(threads, blocks(owned) * kBlockSize);
    record_justified<<<blocks(justify_threads), kBlockSize>>>(
        proof, work.scan.data(), owned, proof_status, reinterpret_cast<const Word*>(shared.data()),
        justify_layout, scratch, work.patterns.data(), stored);
    if (auto status = launched("record_justified"); !status) return status;
    for (std::uint32_t first = 0; first < owned; first += run_threads) {
      const auto run = std::min(run_threads, owned - first);
      record_windows<<<(run + window_block_threads - 1) / window_block_threads,
                       window_block_threads, window_shared>>>(
          proof, proof_layout, scratch, shared_windows, work.scan.data(), first, owned,
          proof_status, work.patterns.data(), stored);
      if (auto status = launched("record_windows"); !status) return status;
    }
  }
  std::uint32_t summary[count_words];
  if (auto status = detail::copy_and_wait(summary, counts, sizeof(summary),
                                          cudaMemcpyDeviceToHost, nullptr); !status) return status;
  stats.proved = summary[1];
  stats.refuted = summary[2] + pre_refuted;
  stats.pre_refuted = pre_refuted;
  stats.unknown = summary[3];
  stats.patterns = summary[count_words - 3];
  // The stored counterexamples, packed on the device into the uploaded patterns.
  std::uint32_t window_slots = 0;
  if (auto status = pack_on_device(work.patterns.data(), stats.patterns, g.first_and,
                                   work.pack_rows, work.pack_state, work.sat_patterns,
                                   window_slots);
      !status) return status;
  // ---- few inputs: every assignment of them settles what the windows leave open.
  std::vector<std::uint32_t> separating;
  if (enumerate && stats.unknown) {
    // The simulation words, 16 per node here, are free: the next user fills them again.
    auto* space = shared.data();
    const auto take = [&](std::size_t count) { return std::exchange(space, space + count); };
    const OpenCone cone{take(3),    take(candidates), take(candidates), take(nodes),
                        take(ands), take(ands),       take(level_end.size() + 1)};
    const auto levels = static_cast<std::uint32_t>(level_end.size());
    gather_cone<<<1, kBlockSize>>>(proof, proof_status, graph.and_by_level_,
                                   graph.device_level_begin_, levels, cone);
    if (auto status = launched("gather_cone"); !status) return status;
    std::uint32_t sizes[3];
    if (auto status = detail::copy_and_wait(sizes, cone.counts, sizeof(sizes),
                                            cudaMemcpyDeviceToHost, nullptr); !status)
      return status;
    const auto [open, cone_ands, cone_levels] = sizes;
    const auto words = inputs <= 6 ? 1u : 1u << (inputs - 6);
    const auto row_bytes = (std::size_t{g.first_and} + cone_ands) * sizeof(Word);
    if (auto status = reserve_scratch(std::max(justify_bytes, row_bytes)); !status) return status;
    const auto grid = std::clamp<std::size_t>(justify_bytes / row_bytes, 1, words);
    enumerate_inputs<<<static_cast<std::uint32_t>(grid), kBlockSize>>>(
        proof, cone, open, cone_ands, cone_levels, words, reinterpret_cast<Word*>(scratch));
    if (auto status = launched("enumerate_inputs"); !status) return status;
    settle_open<<<blocks(open), kBlockSize>>>(cone, open, proof_status);
    if (auto status = launched("settle_open"); !status) return status;
    separating.resize(open);
    if (auto status = detail::copy_and_wait(separating.data(), cone.found, open * sizeof(std::uint32_t),
                                            cudaMemcpyDeviceToHost, nullptr); !status) return status;
    std::erase(separating, OpenCone::kNone);
    stats.refuted += static_cast<std::uint32_t>(separating.size());
    stats.proved += open - static_cast<std::uint32_t>(separating.size());
    stats.unknown = 0;
    // The commit takes its count of merges from the proof counters.
    if (auto status = detail::copy_and_wait(&counts->proved, &stats.proved, sizeof(stats.proved),
                                            cudaMemcpyHostToDevice, nullptr); !status) return status;
    std::ranges::sort(separating);
    const auto repeated = std::ranges::unique(separating);
    separating.erase(repeated.begin(), repeated.end());
  }
  if (auto status = lap(stats.prove_ns, "GPU proof"); !status) return status;

  // ---- refinement and SAT, for the candidates the window proof leaves open.
  //
  // First the counterexamples the window proof just stored are simulated, and an open
  // candidate that differs from its representative there is refuted. The rest go to the SAT
  // stage in waves, lowest (level, ID) first. Each wave is solved on the CPU against the
  // merges proven before it, both by the window proof and by earlier waves; its
  // counterexamples are simulated on the device and refute open candidates of later waves.
  // A wave sees only the proofs of earlier ones, so the result does not depend on threads.
  const auto fraig_sat_stage = [&]() -> Status {
    // Copies run asynchronously against host buffers of this stage; an error return waits
    // for them before the buffers go away.
    const auto drain = [](Status status) {
      static_cast<void>(cudaStreamSynchronize(nullptr));
      return status;
    };
    const auto stage_start = Clock::now();
    auto* values = reinterpret_cast<Word*>(shared.data());
    auto* open_counts = reinterpret_cast<OpenCounts*>(owners + owner_count);
    const auto read_counts = [&](OpenCounts& out) {
      return detail::copy_and_wait(&out, open_counts, sizeof(out), cudaMemcpyDeviceToHost, nullptr);
    };
    const auto clear_counts = [&] {
      return detail::check(cudaMemsetAsync(open_counts, 0, sizeof(OpenCounts)), "clear open counts");
    };
    // Simulates `count` patterns, a sweep at a time, and refutes the open candidates that
    // differ from their representative there: those of the device list `list` whose host
    // state is `state`, or, without a list, all candidates by their proof status.
    const auto simulate_patterns = [&](std::uint32_t count, auto apply, auto split) -> Status {
      Simulation s{values, reinterpret_cast<Word*>(work.signatures.data()), 0};
      for (std::uint32_t begin = 0; begin < count; begin += kSweepPatterns) {
        s.sweep = work.next_sweep++;
        fill_inputs<<<blocks(g.first_and), kBlockSize>>>(g.first_and, s, random_words);
        apply(s, begin, std::min(kSweepPatterns, count - begin));
        fold_inputs<<<blocks(g.first_and), kBlockSize>>>(g.first_and, s);
        if (auto status = simulate_ands(s); !status) return status;
        split();
        if (auto status = launched("split"); !status) return status;
      }
      return {};
    };
    const auto split_all = [&] {
      split_open<<<blocks(candidates), kBlockSize>>>(values, work.candidates.data(), representative,
                                                     candidates, proof_status, split);
    };

    // The positions of the packed counterexamples the window proof just stored, [from, to).
    // The packing left them uploaded; the SAT waves reuse the buffer only after the last.
    const auto window_patterns = [&](std::uint32_t from, std::uint32_t to) -> Status {
      if (from >= to) return {};
      return simulate_patterns(to - from, [&](Simulation s, std::uint32_t begin, std::uint32_t n) {
        apply_sat_patterns<<<blocks(n), kBlockSize>>>(
            s, work.sat_patterns.data() + from + begin,
            work.sat_patterns.data() + window_slots + 1, n);
      }, split_all);
    };
    // One sweep of them, or of random patterns: either way the simulation words end up
    // holding 512 patterns, which guide the justification.
    const auto first_sweep = std::min(window_slots, kSweepPatterns);
    if (first_sweep) {
      if (auto status = window_patterns(0, first_sweep); !status) return status;
    } else {
      if (auto status = simulate_patterns(1, [](Simulation, std::uint32_t, std::uint32_t) {},
                                          split_all); !status) return status;
    }

    // ---- justification over the candidates still open. While they are fewer than the
    // threads, several attempts of one candidate run side by side.
    auto* list = work.scan.data();
    if (auto status = clear_counts(); !status) return status;
    list_open<<<blocks(candidates), kBlockSize>>>(proof_status, candidates, list, open_counts);
    if (auto status = launched("list_open"); !status) return status;
    OpenCounts counts_now{};
    if (auto status = read_counts(counts_now); !status) return status;
    const std::uint32_t listed = counts_now.open;
    if (!listed) {
      if (auto status = detail::copy_and_wait(&stats.split, split, sizeof(stats.split),
                                              cudaMemcpyDeviceToHost, nullptr); !status)
        return status;
      stats.refine_ns = ns_since(stage_start);
      phase = Clock::now();
      return {};
    }
    // Keys, indices, two work lists, then one state byte per open candidate.
    if (auto status = work.open.reserve_released(std::size_t{listed} * 5 + listed / 4 + 4); !status)
      return status;
    auto* keys = reinterpret_cast<unsigned long long*>(work.open.data());
    auto* index = work.open.data() + 2 * std::size_t{listed};
    std::uint32_t* lists[2] = {index + listed, index + 2 * std::size_t{listed}};
    auto* open_state = reinterpret_cast<std::uint8_t*>(index + 3 * std::size_t{listed});
    const unsigned cpu_threads = detail::sat_threads(options.threads);
    // Attempt k follows pattern k of the last sweep where it has the choice.
    constexpr std::uint32_t attempts = kJustifyAttempts;
    const std::uint32_t* current = list;
    std::uint32_t remaining = listed;
    // Attempt 0 ran before the window proof. While the list is longer than the threads, every
    // attempt is a full pass. The passes stop once one refutes fewer pairs than the CPU
    // threads, or once the last two refuted less than their share (kJustifyYield): on some
    // graphs the open pairs are nearly all ones that greedy justification keeps failing on.
    // The attempts after that run beside the SAT stage, on the jobs no CPU thread has taken.
    std::uint32_t attempts_done = 1;
    std::uint64_t last_refuted = 0, last_tried = 0;  // the pass before, tried in attempts
    for (std::uint32_t turn = 0; attempts_done < attempts && remaining; ++turn) {
      const auto done = attempts_done;
      const auto batch = std::clamp(threads / remaining, 1u, attempts - done);
      const auto items = std::min<std::size_t>(std::size_t{remaining} * batch, threads);
      justify_open<<<blocks(static_cast<std::uint32_t>(items)), kBlockSize>>>(
          g, a.level, values, representative, work.candidates.data(), current, remaining, done,
          batch, justify_layout, scratch, proof_status);
      if (auto status = launched("justify_open"); !status) return status;
      attempts_done += batch;
      if (auto status = clear_counts(); !status) return status;
      auto* next = lists[turn % 2];
      compact_open<<<blocks(remaining), kBlockSize>>>(current, remaining, proof_status, next,
                                                      open_counts);
      if (auto status = launched("compact_open"); !status) return status;
      if (auto status = read_counts(counts_now); !status) return status;
      const auto tried = remaining;
      const auto refuted_now = remaining - counts_now.open;
      remaining = counts_now.open;
      current = next;
      if (refuted_now < cpu_threads) break;
      const std::uint64_t tried_now = std::uint64_t{tried} * batch;
      if (turn > 0 && (last_refuted + refuted_now) * kJustifyYield < last_tried + tried_now) break;
      last_refuted = refuted_now;
      last_tried = tried_now;
    }
    // The cones too large for the working arrays of one thread: again with the arrays of
    // eight threads, on an eighth of the threads, for a few attempts.
    if (large_threads) {
      if (auto status = clear_counts(); !status) return status;
      take_too_large<<<blocks(listed), kBlockSize>>>(list, listed, proof_status, lists[0],
                                                     open_counts);
      if (auto status = read_counts(counts_now); !status) return status;
      const auto large = counts_now.open;
      if (large) {
        const auto batch = std::clamp(large_threads / large, 1u, std::min(attempts, 4u));
        justify_open<<<blocks(static_cast<std::uint32_t>(std::min<std::size_t>(
                           std::size_t{large} * batch, large_threads))), kBlockSize>>>(
            g, a.level, values, representative, work.candidates.data(), lists[0], large, 0, batch,
            large_layout, scratch, proof_status);
        if (auto status = launched("justify_open"); !status) return status;
      }
    }

    // The other window counterexamples, then sweeps of random patterns while a sweep refutes
    // at least as many candidates as there are CPU threads. Packed, the counterexamples fill
    // few sweeps, while random patterns go on refuting: on leon3_opt about 200 sweeps refute
    // a few hundred to a few thousand each and halve the SAT calls.
    if (auto status = window_patterns(first_sweep, window_slots); !status) return status;
    // The count after one sweep is the count before the next: one read per sweep.
    std::uint32_t before = 0;
    if (auto status = detail::copy_and_wait(&before, split, sizeof(before), cudaMemcpyDeviceToHost, nullptr);
        !status) return status;
    for (std::uint32_t after = 0;; before = after) {
      if (auto status = simulate_patterns(1, [](Simulation, std::uint32_t, std::uint32_t) {},
                                          split_all); !status) return status;
      if (auto status = detail::copy_and_wait(&after, split, sizeof(after), cudaMemcpyDeviceToHost, nullptr);
          !status) return status;
      if (after - before < cpu_threads) break;
    }

    // ---- the candidates still open, sorted by (level, ID) on the device.
    if (auto status = clear_counts(); !status) return status;
    // The proved candidates and their representatives, then those of the open ones.
    if (auto status = work.pairs.reserve_released(2 * std::size_t{stats.proved} + listed); !status)
      return status;
    collect_open<<<blocks(listed), kBlockSize>>>(a.level, work.candidates.data(), list, listed,
                                                proof_status, representative, keys, index,
                                                work.pairs.data() + 2 * std::size_t{stats.proved},
                                                open_counts);
    if (auto status = launched("collect_open"); !status) return status;
    if (auto status = read_counts(counts_now); !status) return status;
    const std::uint32_t open = counts_now.open;
    stats.justified = listed - open;
    if (!open) {
      stats.refine_ns = ns_since(stage_start);
      phase = Clock::now();
      return {};
    }
    // From here on the open candidates are numbered in (level, ID) order, sorted on the
    // device: keys, list and representatives.
    auto* open_target = work.pairs.data() + 2 * std::size_t{stats.proved};
    {
      std::size_t sort_bytes = 0;
      const auto sort = [&](void* temp, unsigned long long* sorted_keys,
                            std::uint32_t* sorted_index) {
        return detail::check(cub::DeviceRadixSort::SortPairs(temp, sort_bytes, keys, sorted_keys,
                                                             index, sorted_index, open),
                             "sort open candidates");
      };
      if (auto status = sort(nullptr, nullptr, nullptr); !status) return status;
      // Sorted keys, sorted list, then cub's scratch on a 256-byte boundary.
      const std::size_t temp_at = aligned_words(3 * std::size_t{open});
      if (auto status = scan_scratch_.reserve(temp_at + (sort_bytes + 3) / 4); !status)
        return status;
      auto* sorted_keys = reinterpret_cast<unsigned long long*>(scan_scratch_.data());
      auto* sorted_index = scan_scratch_.data() + 2 * std::size_t{open};
      if (auto status = sort(scan_scratch_.data() + temp_at, sorted_keys, sorted_index); !status)
        return status;
      sorted_open<<<blocks(open), kBlockSize>>>(sorted_keys, sorted_index, representative, open,
                                                keys, index, open_target);
      if (auto status = launched("sorted_open"); !status) return status;
    }
    std::vector<unsigned long long> key_host(open);
    if (auto status = detail::copy_and_wait(key_host.data(), keys, open * sizeof(*keys),
                                            cudaMemcpyDeviceToHost, nullptr); !status)
      return drain(std::move(status));
    std::vector<NodeId> nodes_of(open);
    for (std::uint32_t k = 0; k < open; ++k) nodes_of[k] = static_cast<NodeId>(key_host[k]);
    std::vector<std::uint8_t> state(open, kUnknown);

    // Host copies for the encoding: the fanins, and the representatives of the proved and
    // the open candidates. The other entries of `target` are never read.
    if (auto status = clear_counts(); !status) return drain(std::move(status));
    list_proved<<<blocks(candidates), kBlockSize>>>(work.candidates.data(), representative,
                                                   proof_status, candidates, work.pairs.data(),
                                                   open_counts);
    if (auto status = launched("list_proved"); !status) return drain(std::move(status));
    auto fanin0 = std::make_unique_for_overwrite<Lit[]>(nodes);
    auto fanin1 = std::make_unique_for_overwrite<Lit[]>(nodes);
    auto target = std::make_unique_for_overwrite<Lit[]>(nodes);
    std::vector<std::uint32_t> pairs(2 * std::size_t{stats.proved});
    for (const auto& [to, from, bytes] : {
             std::tuple<void*, const void*, std::size_t>{fanin0.get(), g.fanin0, nodes * 4},
             {fanin1.get(), g.fanin1, nodes * 4},
             {pairs.data(), work.pairs.data(), pairs.size() * 4}}) {
      if (auto status = detail::check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost),
                                      "copy fraig graph to host"); !status) return drain(std::move(status));
    }
    std::vector<Lit> open_target_host(open);
    if (auto status = detail::copy_and_wait(open_target_host.data(), open_target, open * sizeof(Lit),
                                            cudaMemcpyDeviceToHost, nullptr); !status) return drain(std::move(status));
    std::vector<std::atomic<detail::SatNode>> node_state(nodes);
    for (std::size_t k = 0; k < pairs.size(); k += 2) {
      node_state[pairs[k]] = detail::SatNode::kMerged;
      target[pairs[k]] = pairs[k + 1];
    }
    for (std::uint32_t k = 0; k < open; ++k) {
      node_state[nodes_of[k]] = detail::SatNode::kJob;
      target[nodes_of[k]] = open_target_host[k];
    }

    // Simulates the counterexamples of `offsets` and `literals` and refutes the open
    // candidates whose `state` is kUnknown and that differ from their representative there.
    const auto refine = [&](std::span<const std::uint32_t> offsets,
                            std::span<const Lit> literals) -> Status {
      const auto count = static_cast<std::uint32_t>(offsets.size() - 1);
      if (auto status = detail::check(cudaMemcpyAsync(open_state, state.data(), open,
                                                      cudaMemcpyHostToDevice), "copy open state");
          !status) return drain(std::move(status));
      if (auto status = upload_sat(offsets, literals); !status) return drain(std::move(status));
      if (auto status = simulate_patterns(count, [&](Simulation s, std::uint32_t begin, std::uint32_t n) {
            apply_sat_patterns<<<blocks(n), kBlockSize>>>(
                s, work.sat_patterns.data() + begin, work.sat_patterns.data() + count + 1, n);
          }, [&] {
            split_list<<<blocks(open), kBlockSize>>>(values, work.candidates.data(), representative,
                                                     index, open, open_state, split);
          }); !status) return drain(std::move(status));
      return detail::copy_and_wait(state.data(), open_state, open, cudaMemcpyDeviceToHost, nullptr);
    };
    // ---- SAT on the CPU threads, while this thread simulates their counterexamples on the
    // device and cancels the jobs they refute.
    const detail::SatGraph sat_graph{{fanin0.get(), nodes}, {fanin1.get(), nodes}, {target.get(), nodes},
                                     node_state, g.first_and};
    const auto solve_start = Clock::now();
    {
      std::vector<std::uint8_t> known(open, 0);
      if (!known_open.empty()) {
        std::unordered_map<NodeId, const detail::Fraig::OpenPair*> left_open;
        for (const auto& pair : known_open) left_open.emplace(pair.node, &pair);
        for (std::uint32_t k = 0; k < open; ++k) {
          const auto at = left_open.find(nodes_of[k]);
          if (at == left_open.end() || at->second->representative != target[nodes_of[k]]) continue;
          known[k] = at->second->over_budget ? detail::kKnownOverBudget : detail::kKnownOpen;
          ++stats.sat_known_open;
        }
      }
      detail::SatStage sat(sat_graph, nodes_of, known, cpu_threads, options.conflicts,
                           work.near_limit);
      std::vector<std::uint32_t> refuted;
      std::vector<std::uint32_t> offsets{0};
      std::vector<Lit> literals;
      std::vector<std::uint8_t> too_large(open, 0);
      // The jobs whose counterexample a wave has simulated, and so folded into the signatures.
      std::vector<std::uint8_t> folded(open, 0);
      // The jobs no thread has taken, as kUnknown in `state`; for justification, without
      // those whose cone it found too large. A counterexample may refute those as well.
      const auto snapshot = [&](bool justify) {
        std::uint32_t waiting = 0;
        for (std::uint32_t k = 0; k < open; ++k) {
          const bool idle =
              sat.outcome(k) == detail::SatOutcome::kWaiting && !(justify && too_large[k]);
          state[k] = idle ? kUnknown : kProved;  // kProved: not to be examined
          waiting += idle;
        }
        return waiting;
      };
      const auto cancel_refuted = [&] {
        for (std::uint32_t k = 0; k < open; ++k) {
          if (state[k] == kTooLarge) too_large[k] = 1;
          if (state[k] == kRefuted && sat.outcome(k) == detail::SatOutcome::kWaiting)
            stats.sat_cancelled += sat.cancel(k);
        }
      };
      for (;;) {
        sat.take_refuted(refuted);
        if (sat.finished()) break;
        if (sat.all_taken()) refuted.clear();
        if (attempts_done < attempts && !sat.all_taken()) {
          const auto waiting = snapshot(true);
          if (waiting) {
            const auto batch = std::clamp(threads / waiting, 1u, attempts - attempts_done);
            if (auto status = detail::check(cudaMemcpyAsync(open_state, state.data(), open,
                                                            cudaMemcpyHostToDevice), "copy open state");
                !status) return drain(std::move(status));
            justify_jobs<<<blocks(static_cast<std::uint32_t>(std::min<std::size_t>(
                               std::size_t{open} * batch, threads))), kBlockSize>>>(
                g, a.level, values, representative, work.candidates.data(), index, open,
                attempts_done, batch, justify_layout, scratch, open_state);
            if (auto status = launched("justify_jobs"); !status) return drain(std::move(status));
            if (auto status = detail::copy_and_wait(state.data(), open_state, open,
                                                    cudaMemcpyDeviceToHost, nullptr); !status)
              return drain(std::move(status));
            attempts_done += batch;
            cancel_refuted();
            continue;
          }
          attempts_done = attempts;
        }
        if (!refuted.empty() && !sat.all_taken()) {
          offsets.assign(1, 0);
          literals.clear();
          for (const auto job : refuted) {
            folded[job] = 1;
            const auto cex = sat.counterexample(job);
            literals.insert(literals.end(), cex.begin(), cex.end());
            offsets.push_back(static_cast<std::uint32_t>(literals.size()));
          }
          refuted.clear();
          snapshot(false);
          if (auto status = refine(offsets, literals); !status) return drain(std::move(status));
          cancel_refuted();
          ++stats.sat_waves;
          continue;
        }
        sat.wait();
      }
      if (auto error = sat.join()) {
        try {
          std::rethrow_exception(error);
        } catch (const std::exception& e) {
          return std::unexpected(std::string("fraig SAT: ") + e.what());
        } catch (...) {
          return std::unexpected("fraig SAT: unknown worker exception");
        }
      }
      // In job order, so that the stored patterns do not depend on the schedule.
      for (std::uint32_t k = 0; k < open; ++k) {
        switch (sat.outcome(k)) {
          case detail::SatOutcome::kProved:
            state[k] = kProved;
            ++stats.sat_proved;
            break;
          case detail::SatOutcome::kRefuted: {
            state[k] = kRefuted;
            ++stats.sat_refuted;
            // Kept for the next round when no wave folded it in, up to the bound of the
            // window patterns.
            if (folded[k] || work.sat_offsets.size() > kRoundPatterns) break;
            const auto cex = sat.counterexample(k);
            work.sat_literals.insert(work.sat_literals.end(), cex.begin(), cex.end());
            work.sat_offsets.push_back(static_cast<std::uint32_t>(work.sat_literals.size()));
            ++stats.sat_patterns;
            break;
          }
          case detail::SatOutcome::kCancelled:
            state[k] = kRefuted;
            break;
          default:
            state[k] = kUnknown;
            ++stats.sat_open;
            work.open_pairs.push_back({nodes_of[k], target[nodes_of[k]], sat.over_budget(k)});
            break;
        }
      }
      stats.sat_calls = stats.sat_proved + stats.sat_refuted + stats.sat_open;
      stats.sat_heads = sat.heads();
      stats.sat_escalated = sat.escalated();
    }
    const auto sat_ns = ns_since(solve_start);
    if (auto status = detail::check(cudaMemcpyAsync(open_state, state.data(), open,
                                                    cudaMemcpyHostToDevice), "copy open state");
        !status) return drain(std::move(status));
    scatter_state<<<blocks(open), kBlockSize>>>(index, open, open_state, proof_status);
    if (auto status = launched("scatter_state"); !status) return drain(std::move(status));
    // The commit takes its count of merges from the proof counters.
    const std::uint32_t total = stats.proved + stats.sat_proved;
    if (auto status = detail::check(cudaMemcpyAsync(&counts->proved, &total, sizeof(total),
                                                    cudaMemcpyHostToDevice), "copy fraig count");
        !status) return drain(std::move(status));
    if (auto status = detail::copy_and_wait(&stats.split, split, sizeof(stats.split),
                                            cudaMemcpyDeviceToHost, nullptr); !status)
      return drain(std::move(status));
    stats.sat_ns = sat_ns;
    stats.refine_ns = ns_since(stage_start) - sat_ns;
    phase = Clock::now();
    return {};
  };
  if (options.conflicts && stats.unknown) {
    if (auto status = fraig_sat_stage(); !status) return status;
  } else if (window_slots) {
    // Not simulated in this round: kept, packed, for the next.
    work.sat_offsets.resize(std::size_t{window_slots} + 1);
    if (auto status = detail::copy_and_wait(work.sat_offsets.data(), work.sat_patterns.data(),
                                            work.sat_offsets.size() * 4, cudaMemcpyDeviceToHost,
                                            nullptr); !status) return status;
    work.sat_literals.resize(work.sat_offsets.back());
    if (auto status = detail::copy_and_wait(work.sat_literals.data(),
                                            work.sat_patterns.data() + window_slots + 1,
                                            work.sat_literals.size() * 4, cudaMemcpyDeviceToHost,
                                            nullptr); !status) return status;
  }
  // The assignments that separated pairs join them.
  for (const auto assignment : separating) {
    if (work.sat_offsets.size() > kRoundPatterns) break;
    for (NodeId n = 1; n <= inputs; ++n)
      work.sat_literals.push_back((n << 1) | ((assignment >> (n - 1)) & 1u));
    work.sat_offsets.push_back(static_cast<std::uint32_t>(work.sat_literals.size()));
  }

  // ---- the proved candidates, as a selection for the commit.
  if (!stats.proved && !stats.sat_proved) return {};
  constexpr auto record_size = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
  if (auto status = evaluator_.selected_.reserve_released(
          std::size_t{stats.proved + stats.sat_proved} * record_size + nodes + 1); !status)
    return status;
  auto* winner_by_root = evaluator_.selected_.data();
  auto* candidate_count = winner_by_root + nodes;
  auto* records = reinterpret_cast<ReplacementRecord*>(candidate_count + 1);
  if (auto status = detail::check(
          cudaMemsetAsync(winner_by_root, 0, nodes * sizeof(std::uint32_t)),
          "clear fraig winners"); !status) return status;
  if (auto status = detail::check(
          cudaMemcpyAsync(candidate_count, &counts->proved, sizeof(std::uint32_t),
                          cudaMemcpyDeviceToDevice), "copy fraig candidate count");
      !status) return status;
  list_merges<<<blocks(candidates), kBlockSize>>>(proof, proof_status, merged, records,
                                                 winner_by_root);
  if (auto status = launched("list_merges"); !status) return status;
  // The commit reads the counts from the selection buffer; the proof counters go away.
  evaluator_.selected_view_ = {candidate_count, candidate_count, records, winner_by_root, 0, 0};
  return {};
}

Result<Snapshot> RewriteEngine::fraig_impl(const Aig* input, std::uint32_t max_depth,
                                           const FraigOptions& options,
                                           std::vector<FraigStats>* profile) {
  if (profile) profile->clear();
  int current = input ? -1 : published_;
  auto free_slot = [&] {
    for (int slot = 0; slot < static_cast<int>(graphs_.size()); ++slot) {
      if (slot != published_ && slot != current) return slot;
    }
    std::unreachable();
  };
  if (current < 0 && !input) return invalid("GPU fraig has no snapshot");
  if (current >= 0 && max_depth < graphs_[current].depth())
    return invalid("max depth is below the current depth");
  if (!fraig_) fraig_.reset(new detail::Fraig);
  if (auto status = fraig_->discard(); !status) return backend_error(status);

  for (std::uint32_t round = 0; options.rounds == 0 || round < options.rounds; ++round) {
    const auto start = Clock::now();
    FraigStats stats;
    const bool fresh = current < 0;
    if (fresh) {
      current = free_slot();
      if (auto uploaded = upload_input(*input, current); !uploaded)
        return std::unexpected(uploaded.error());
    }
    auto& graph = graphs_[current];
    if (auto status = analyze_current(graph); !status) {
      if (fresh) drop_input(current);
      return backend_error(status);
    }
    if (fresh) {
      if (auto admitted = admit_analyzed_input(current, max_depth); !admitted)
        return std::unexpected(admitted.error());
    }
    const auto before = graph.view().node_count - graph.view().first_and;
    const auto old_depth = graph.depth();
    stats.ands_before = before;
    if (!before) break;
    if (auto status = fraig_round(graph, options, stats, profile != nullptr); !status)
      return backend_error(status);

    if (stats.proved || stats.sat_proved) {
      const auto commit_start = Clock::now();
      const int next_slot = free_slot();
      auto& next = graphs_[next_slot];
      // The proof kernels are done with their scratch. Every merge names a node at or
      // below the level of the node it replaces, so no level rises and one attempt suffices.
      if (auto status = fraig_->candidates.discard(); !status) return backend_error(status);
      if (auto status = fraig_->status.discard(); !status) return backend_error(status);
      if (auto status = fraig_->representative.discard(); !status) return backend_error(status);
      ranked_commit_.enabled = analysis_.ranked_revision_ == graph.revision_;
      ranked_commit_.has_pruned = false;
      AigView view;
      detail::CommitResult result;
      if (auto status = detail::commit_device(graph.view(), analysis_.view(),
              evaluator_.selected_view(), old_depth, max_depth, detail::DepthRetry::none,
              evaluator_.results_, scan_scratch_, next.storage_, view, result, &ranked_commit_,
              nullptr, {}, /*root_order=*/true);
          !status) return backend_error(status);
      evaluator_.selected_view_ = {};
      if (result.unresolved) return invalid("GPU commit could not resolve fraig merges");
      if (result.depth > max_depth || result.depth > old_depth)
        return invalid("fraig raised the depth");
      stats.merged = result.committed;
      next.set_resident(view, result.depth);
      if (result.ranked) ranked_commit_.seed_revision = next.revision_;
      // The commit's scratch is free again: it holds the images during the transfer.
      bool complete = false;
      if (auto status = transfer_signatures(
              graph.view(), graph.level_begin_, graph.and_by_level_, graph.device_level_begin_,
              view, evaluator_.selected_.data(),
              reinterpret_cast<const Word*>(fraig_->signatures.data()), fraig_->carried,
              evaluator_.results_, complete, fraig_->open_pairs);
          !status) return backend_error(status);
      fraig_->signatures.swap(fraig_->carried);
      fraig_->signatures_valid = complete;
      if (auto status = fraig_->carried.discard(); !status) return backend_error(status);
      current = next_slot;
      if (profile) {
        if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU fraig commit");
            !status) return backend_error(status);
        stats.commit_ns = ns_since(commit_start);
      }
    }
    stats.ands_after = graphs_[current].view().node_count - graphs_[current].view().first_and;
    stats.total_ns = ns_since(start);
    if (profile) profile->push_back(stats);
    // With --rounds 0, a round without a merge ends the command: the classes it split
    // rarely hold a merge, and on some graphs every round splits a few more without end.
    // Otherwise a round that refutes nothing either ends it, as the next would be the same.
    if (!stats.proved && !stats.sat_proved &&
        (options.rounds == 0 || (!stats.refuted && !stats.sat_refuted))) break;
  }

  if (auto status = fraig_->discard(); !status) return backend_error(status);
  const auto ands = graphs_[current].view().node_count - graphs_[current].view().first_and;
  if (auto status = evaluator_.release_pass(ands >= detail::kSparseCandidateAnds); !status)
    return backend_error(status);
  published_ = current;
  return Snapshot{ands, graphs_[current].depth()};
}

}  // namespace aig::gpu
