// Functional reduction: nodes that random simulation cannot tell apart are compared with the
// lowest member of their class, and a node is merged into that member only after a proof.
//
//   simulate -> classes -> candidates -> proof -> zero-AND replacements -> commit
//
// Simulation, signatures and counterexamples only decide which pairs are examined. A merge
// rests on the proof alone.
#include "gpu/rewrite.hpp"

#include <algorithm>
#include <chrono>
#include <cub/device/device_scan.cuh>

#include "commit.cuh"
#include "fraig.cuh"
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
// Counterexamples stored per round and in total. Each sweep of them costs one more pass.
constexpr std::uint32_t kRoundPatterns = 4 * kSweepPatterns;
constexpr std::uint32_t kMaxPatterns = 32 * kSweepPatterns;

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
  Word* signatures;  // bit 0: the node's value under pattern 0; the rest: a hash of its words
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
  fold(s, node);
}

__global__ void fill_inputs(NodeId first_and, Simulation s, std::uint32_t random_words) {
  const NodeId node = thread_index();
  if (node >= first_and) return;
  Word* out = s.values + std::size_t{node} * kSweepWords;
  for (std::uint32_t w = 0; w < kSweepWords; ++w)
    out[w] = node ? input_word(node, s.sweep * kSweepWords + w, random_words) : 0;
}

// A stored counterexample owns one bit position of the sweep. Its inputs take the recorded
// values there; every other input keeps its random value.
__global__ void apply_patterns(Simulation s, const std::uint32_t* records,
                               std::uint32_t record_words, std::uint32_t count) {
  const auto i = thread_index();
  if (i >= count) return;
  const auto* record = records + std::size_t{i} * record_words;
  const Word bit = Word{1} << (i % 64);
  for (std::uint32_t k = 0; k < record[0]; ++k) {
    const Lit lit = record[1 + k];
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
constexpr std::uint16_t kNone = 0xffff;
// Words of leaf patterns evaluated before the two roots are compared.
constexpr std::uint32_t kChunkWords = 1;
// Blocks of proof threads per multiprocessor. Every thread has its own working arrays, and
// the kernel is bound by the memory traffic to them: on a 4090 two blocks prove 8M
// candidates 8% faster than three and 25% faster than four, with two thirds and half of
// the arrays.
constexpr std::uint32_t kProofBlocksPerProcessor = 2;
// The frontier may pass the leaf limit by this factor before the growth gives up on
// coming back under it.
constexpr std::uint32_t kFrontierFactor = 8;

// Byte offsets of one thread's working arrays. The arrays of the 32 lanes of a warp are
// interleaved element by element, as in resub: lanes that touch the same element share a
// cache line.
struct Layout {
  std::uint32_t max_leaves, max_window;
  std::uint32_t nodes, leaves, hash_mask, cone;
  std::uint32_t value, id, leaf_fanin, leaf_key, gate;
  std::uint32_t fanin, expanded, slot, hash, leaf_node, stack, variable;
  std::uint32_t want;
  std::uint32_t bytes;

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
    l.value = take(l.cone * kChunkWords, 8);
    l.id = take(l.nodes, 4);
    // The leaf list is dead once the window has grown. The gates and the stack of the
    // evaluation that follows take its place.
    l.leaf_fanin = l.gate = take(std::max(2 * l.leaves, l.cone), 4);
    l.leaf_key = l.stack = take(std::max(l.leaves, (l.cone + 3) / 2), 4);
    l.fanin = take(2 * l.nodes, 2);
    l.expanded = take(l.nodes, 2);
    l.slot = take(l.nodes, 2);
    l.hash = take(hash, 2);
    l.leaf_node = take(l.leaves, 2);
    l.variable = take(max_leaves, 2);
    // One per leaf variable and per gate, and one for the constant.
    l.want = take(max_leaves + l.cone + 1, 1);
    l.bytes = (at + 7) / 8 * 8;
    return l;
  }
};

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
};

// The joint window of a candidate and its representative. It grows from both nodes at
// once: the leaf whose expansion adds the fewest new leaves goes first, ties to the highest
// level. The proof uses the last frontier that had at most max_leaves leaves.
struct Window {
  ProofInput in;
  Layout layout;
  Rows rows;
  std::uint32_t nodes = 0;   // window nodes, leaves and cone
  std::uint32_t open = 0;    // AND leaves, the ones that can be expanded
  std::uint32_t fixed = 0;   // leaves that are inputs
  std::uint32_t cone = 0;    // expanded nodes

  __device__ NodeId& id(std::uint32_t i) const { return rows.at<NodeId>(layout.id, i); }
  // Local index and complement bit of a fanin of an expanded node.
  __device__ std::uint16_t& fanin(std::uint32_t i, std::uint32_t side) const {
    return rows.at<std::uint16_t>(layout.fanin, 2 * i + side);
  }
  // The step that expanded the node, or kNone for a leaf.
  __device__ std::uint16_t& expanded(std::uint32_t i) const {
    return rows.at<std::uint16_t>(layout.expanded, i);
  }
  __device__ std::uint16_t& slot(std::uint32_t i) const {
    return rows.at<std::uint16_t>(layout.slot, i);
  }
  __device__ std::uint16_t& hash(std::uint32_t i) const {
    return rows.at<std::uint16_t>(layout.hash, i);
  }
  __device__ std::uint16_t& leaf_node(std::uint32_t p) const {
    return rows.at<std::uint16_t>(layout.leaf_node, p);
  }
  __device__ NodeId& leaf_fanin(std::uint32_t p, std::uint32_t side) const {
    return rows.at<NodeId>(layout.leaf_fanin, 2 * p + side);
  }
  // What the growth compares, in one word. Bits 30-31: 1 minus the cost of expanding the
  // leaf, where the cost is the leaves it adds less the one it removes (-1, 0 or 1).
  // Bits 8-29: its level. Bits 0-7: a 4-bit mark of each fanin, which tells without reading
  // the fanins that a node joining the window is not one of them.
  __device__ std::uint32_t& leaf_key(std::uint32_t p) const {
    return rows.at<std::uint32_t>(layout.leaf_key, p);
  }
  __device__ static std::uint32_t mark(NodeId node) { return node * 0x9e3779b1u >> 28; }
  // The operand slots of a gate, 16 bits each: a slot and a complement bit.
  __device__ std::uint32_t& gate(std::uint32_t g) const {
    return rows.at<std::uint32_t>(layout.gate, g);
  }
  __device__ std::uint8_t& want(std::uint32_t s) const {
    return rows.at<std::uint8_t>(layout.want, s);
  }
  __device__ std::uint16_t& stack(std::uint32_t i) const {
    return rows.at<std::uint16_t>(layout.stack, i);
  }
  __device__ std::uint16_t& variable(std::uint32_t i) const {
    return rows.at<std::uint16_t>(layout.variable, i);
  }
  __device__ Word& value(std::uint32_t g, std::uint32_t word) const {
    return rows.at<Word>(layout.value, g * kChunkWords + word);
  }

  __device__ void clear_hash() const {
    for (std::uint32_t i = 0; i <= layout.hash_mask; ++i) hash(i) = 0;
  }

  __device__ std::uint32_t bucket(NodeId node) const {
    return (node * 0x9e3779b1u >> 12) & layout.hash_mask;
  }

  __device__ std::uint32_t find(NodeId node) const {
    for (auto h = bucket(node);; h = (h + 1) & layout.hash_mask) {
      const auto entry = hash(h);
      if (!entry) return kNone;
      if (id(entry - 1u) == node) return entry - 1u;
    }
  }

  __device__ std::uint32_t add(NodeId node) {
    const auto index = nodes++;
    id(index) = node;
    expanded(index) = kNone;
    auto h = bucket(node);
    while (hash(h)) h = (h + 1) & layout.hash_mask;
    hash(h) = static_cast<std::uint16_t>(index + 1);
    return index;
  }

  // Leaves the table empty for the next candidate of this thread. Every entry is found
  // again from its node, whatever was cleared before it: the scan passes over cleared
  // entries instead of stopping at them.
  __device__ void release() const {
    for (std::uint32_t i = 0; i < nodes; ++i) {
      auto h = bucket(id(i));
      while (hash(h) != i + 1) h = (h + 1) & layout.hash_mask;
      hash(h) = 0;
    }
  }

  __device__ void add_leaf(std::uint32_t index) {
    const NodeId node = id(index);
    if (node < in.graph.first_and) {
      ++fixed;
      return;
    }
    const auto p = open++;
    leaf_node(p) = static_cast<std::uint16_t>(index);
    const NodeId left = in.graph.fanin0[node] >> 1, right = in.graph.fanin1[node] >> 1;
    leaf_fanin(p, 0) = left;
    leaf_fanin(p, 1) = right;
    leaf_key(p) = (min(in.level[node], (1u << 22) - 1) << 8) | (mark(left) << 4) | mark(right);
  }

  __device__ void price(std::uint32_t p) const {
    const std::uint32_t inside = (find(leaf_fanin(p, 0)) != kNone) + (find(leaf_fanin(p, 1)) != kNone);
    leaf_key(p) = (leaf_key(p) & 0x3fffffffu) | (inside << 30);
  }

  __device__ void remove_leaf(std::uint32_t p) {
    const auto last = --open;
    if (p == last) return;
    leaf_node(p) = leaf_node(last);
    leaf_fanin(p, 0) = leaf_fanin(last, 0);
    leaf_fanin(p, 1) = leaf_fanin(last, 1);
    leaf_key(p) = leaf_key(last);
  }

  // Moves a node into the cone. Its fanins join the window as leaves unless they are in it.
  // Returns the nodes that joined; the caller prices the leaves from `first_new` on.
  __device__ std::uint32_t expand(std::uint32_t index, std::uint32_t step, NodeId* joined) {
    expanded(index) = static_cast<std::uint16_t>(step);
    ++cone;
    const NodeId node = id(index);
    if (node < in.graph.first_and) return 0;  // the constant
    std::uint32_t count = 0;
    const Lit lits[2] = {in.graph.fanin0[node], in.graph.fanin1[node]};
    for (std::uint32_t side = 0; side < 2; ++side) {
      const NodeId child = lits[side] >> 1;
      auto local = find(child);
      if (local == kNone) {
        local = add(child);
        add_leaf(local);
        joined[count++] = child;
      }
      fanin(index, side) = static_cast<std::uint16_t>((local << 1) | (lits[side] & 1u));
    }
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
        for (std::uint32_t p = 0; p < open; ++p) {
          if (leaf_node(p) != mate) continue;
          remove_leaf(p);
          break;
        }
        expand(mate, 0, joined);
      }
    } else if (mate == kNone) {
      mate = add(other);
      add_leaf(mate);
    }
    for (std::uint32_t p = 0; p < open; ++p) price(p);

    frontier = 0;
    std::uint32_t steps = 0, joined_count = 0, first_new = open;
    for (;;) {
      std::uint32_t best = kNone, best_order = 0;
      const std::uint32_t marks[2] = {joined_count > 0 ? mark(joined[0]) : 16u,
                                      joined_count > 1 ? mark(joined[1]) : 16u};
      for (std::uint32_t p = 0; p < open; ++p) {
        auto key = leaf_key(p);
        if (p < first_new) {
          const auto left = (key >> 4) & 15u, right = key & 15u;
          if (left == marks[0] || left == marks[1] || right == marks[0] || right == marks[1]) {
            std::uint32_t fall = 0;
            for (std::uint32_t k = 0; k < joined_count; ++k)
              fall += (leaf_fanin(p, 0) == joined[k]) + (leaf_fanin(p, 1) == joined[k]);
            if (fall) {
              key += fall << 30;
              leaf_key(p) = key;
            }
          }
        }
        if ((key >> 8) > best_order) {
          best_order = key >> 8;
          best = p;
        }
      }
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
      remove_leaf(best);
      ++steps;
      first_new = open;
      joined_count = expand(index, steps, joined);
      for (auto p = first_new; p < open; ++p) price(p);
      if (open + fixed <= layout.max_leaves) frontier = steps;
    }
  }
};

// Proves or refutes that `node` equals its representative, up to the recorded phase.
// The leaves of the proof frontier are a cut of both nodes: every fanin of an expanded node
// is in the window. Both nodes are evaluated for every assignment of the leaves, so equal
// outputs on all of them mean equal functions of the inputs. A mismatch settles nothing
// unless every leaf is an input. With `record`, a refutation writes its input values there:
// record[0] literals follow, each an input with its value in bit 0.
__device__ std::uint8_t prove_by_window(ProofInput in, Layout layout, Rows rows, NodeId node,
                                        std::uint32_t* record) {
  const Lit target = in.representative[node];
  Window window{in, layout, rows};
  std::uint32_t root = 0, mate = 0, frontier = 0;
  const bool global = window.grow(node, target >> 1, root, mate, frontier);
  window.release();

  // Number the leaves and order the gates below the two nodes, fanins first. A slot below
  // max_leaves is a leaf variable, `zero` is the constant, the others are gates.
  for (std::uint32_t i = 0; i < window.nodes; ++i) window.slot(i) = kNone;
  const std::uint32_t zero = layout.max_leaves + layout.cone;
  std::uint32_t variables = 0, gates = 0;
  for (const auto start : {root, mate}) {
    std::uint32_t depth = 0;
    window.stack(depth++) = static_cast<std::uint16_t>(start);
    while (depth) {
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
        if (variables == layout.max_leaves) return kUnknown;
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
      window.gate(gates) = ((left_slot << 1) | (left & 1u)) | (((right_slot << 1) | (right & 1u)) << 16);
      window.slot(i) = static_cast<std::uint16_t>(layout.max_leaves + gates++);
      --depth;
    }
  }
  const std::uint32_t first = window.slot(root), second = window.slot(mate);
  const std::uint32_t phase = target & 1u;

  // Evaluates the gates for `count` words of leaf values and returns the words where the
  // two nodes differ in `differ`.
  const auto evaluate = [&](std::uint32_t count, auto leaf, Word* differ) {
    const auto read = [&](std::uint32_t operand, std::uint32_t c) {
      const auto s = operand >> 1;
      const Word v = s < layout.max_leaves ? leaf(s, c)
                     : s == zero ? Word{0} : window.value(s - layout.max_leaves, c);
      return (operand & 1u) ? ~v : v;
    };
    for (std::uint32_t g = 0; g < gates; ++g) {
      const auto operands = window.gate(g);
      for (std::uint32_t c = 0; c < count; ++c)
        window.value(g, c) = read(operands & 0xffffu, c) & read(operands >> 16, c);
    }
    bool any = false;
    for (std::uint32_t c = 0; c < count; ++c) {
      differ[c] = read(first << 1, c) ^ read((second << 1) | phase, c);
      any |= differ[c] != 0;
    }
    return any;
  };
  const auto refute = [&](auto on) {
    if (!global) return kUnknown;
    if (record) {
      record[0] = variables;
      for (std::uint32_t v = 0; v < variables; ++v)
        record[1 + v] = (window.id(window.variable(v)) << 1) | (on(v) & 1u);
    }
    return kRefuted;
  };
  Word differ[kChunkWords];

  // Most candidates differ, and many of them on few patterns: a node that is one only
  // when a dozen leaves agree would be found after half the enumeration on average. Ask
  // for the two nodes to differ and push that request down to the leaves, at each gate
  // that must be zero through one fanin. The pattern this gives is then simulated like any
  // other, so a wrong guess costs one pass and proves nothing.
  for (std::uint32_t attempt = 0; attempt < 2; ++attempt) {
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
    const auto leaf = [&](std::uint32_t v, std::uint32_t) {
      return (window.want(v) & 1u) ? ~Word{0} : Word{0};
    };
    if (evaluate(1, leaf, differ)) return refute([&](std::uint32_t v) { return window.want(v); });
  }

  // The proof: every assignment of the leaves, 64 per word.
  constexpr Word kVariable[6] = {0xaaaaaaaaaaaaaaaaULL, 0xccccccccccccccccULL,
                                 0xf0f0f0f0f0f0f0f0ULL, 0xff00ff00ff00ff00ULL,
                                 0xffff0000ffff0000ULL, 0xffffffff00000000ULL};
  const std::uint32_t words = variables <= 6 ? 1u : 1u << (variables - 6);
  const std::uint32_t chunk = min(words, kChunkWords);
  for (std::uint32_t base = 0; base < words; base += chunk) {
    const auto leaf = [&](std::uint32_t v, std::uint32_t c) {
      return v < 6 ? kVariable[v] : (((base + c) >> (v - 6)) & 1u ? ~Word{0} : Word{0});
    };
    if (!evaluate(chunk, leaf, differ)) continue;
    for (std::uint32_t c = 0; c < chunk; ++c) {
      if (!differ[c]) continue;
      const std::uint32_t bit = __ffsll(static_cast<long long>(differ[c])) - 1;
      return refute([&](std::uint32_t v) {
        return v < 6 ? bit >> v : (base + c) >> (v - 6);
      });
    }
  }
  return kProved;
}

__device__ Rows thread_rows(std::uint8_t* scratch, Layout layout) {
  const auto thread = thread_index();
  return {scratch + std::size_t{thread / Rows::kLanes} * layout.bytes * Rows::kLanes,
          thread % Rows::kLanes};
}

struct ProofCounts {
  std::uint32_t next, proved, refuted, unknown;
};

// Every thread takes the next unexamined candidate until none is left. The cost of one
// candidate varies by orders of magnitude, so a fixed share per thread would leave most of
// the device waiting for a few threads.
//
// A refuted candidate competes for one of `owner_count` pattern slots. The lowest candidate
// index wins a slot, which makes the stored patterns independent of the thread schedule.
__global__ void prove_candidates(ProofInput in, Layout layout, std::uint8_t* scratch,
                                 std::uint8_t* status, ProofCounts* counts,
                                 std::uint32_t* owners, std::uint32_t owner_count) {
  const auto rows = thread_rows(scratch, layout);
  Window{in, layout, rows}.clear_hash();
  std::uint32_t tally[3] = {};
  for (;;) {
    const auto i = atomicAdd(&counts->next, 1u);
    if (i >= in.count) break;
    const auto result = prove_by_window(in, layout, rows, in.candidates[i], nullptr);
    status[i] = result;
    ++tally[result];
    if (result == kRefuted && owner_count) atomicMin(owners + i % owner_count, i);
  }
  if (tally[kProved]) atomicAdd(&counts->proved, tally[kProved]);
  if (tally[kRefuted]) atomicAdd(&counts->refuted, tally[kRefuted]);
  if (tally[kUnknown]) atomicAdd(&counts->unknown, tally[kUnknown]);
}

// Repeats the proof of the candidates that own a pattern slot and stores their patterns.
// The order of the stored patterns does not affect the classes.
__global__ void record_patterns(ProofInput in, Layout layout, std::uint8_t* scratch,
                                const std::uint32_t* owners, std::uint32_t owner_count,
                                std::uint32_t* records, std::uint32_t record_words,
                                std::uint32_t* stored) {
  const auto slot = thread_index();
  if (slot >= owner_count || owners[slot] == ~0u) return;
  const auto rows = thread_rows(scratch, layout);
  Window{in, layout, rows}.clear_hash();
  std::uint32_t record[1 + kFraigMaxLeaves];
  if (prove_by_window(in, layout, rows, in.candidates[owners[slot]], record) != kRefuted) return;
  auto* out = records + std::size_t{atomicAdd(stored, 1u)} * record_words;
  for (std::uint32_t k = 0; k <= record[0]; ++k) out[k] = record[k];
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

Status launched(const char* kernel) { return detail::check(cudaGetLastError(), kernel); }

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
  const auto pattern_sweeps = (work.pattern_count + kSweepPatterns - 1) / kSweepPatterns;
  const std::uint32_t record_words = 1 + options.max_leaves;
  const auto& level_end = graph.level_begin_;
  for (std::uint32_t sweep = 0; sweep < random_sweeps + pattern_sweeps; ++sweep) {
    sim.sweep = sweep;
    fill_inputs<<<blocks(g.first_and), kBlockSize>>>(g.first_and, sim, random_words);
    if (sweep >= random_sweeps) {
      const auto begin = (sweep - random_sweeps) * kSweepPatterns;
      const auto count = std::min(kSweepPatterns, work.pattern_count - begin);
      apply_patterns<<<blocks(count), kBlockSize>>>(
          sim, work.patterns.data() + std::size_t{begin} * record_words, record_words, count);
    }
    fold_inputs<<<blocks(g.first_and), kBlockSize>>>(g.first_and, sim);
    for (std::uint32_t level = 1; level < level_end.size();) {
      const auto width = level_end[level] - level_end[level - 1];
      if (width > kBlockSize) {
        simulate_level<<<blocks(width), kBlockSize>>>(
            g, graph.and_by_level_ + level_end[level - 1], width, sim);
        ++level;
        continue;
      }
      auto last = level + 1;
      while (last < level_end.size() && level_end[last] - level_end[last - 1] <= kBlockSize)
        ++last;
      simulate_narrow<<<1, kBlockSize>>>(g, graph.and_by_level_, graph.device_level_begin_,
                                        level, last, sim);
      level = last;
    }
    if (auto status = launched("simulate"); !status) return status;
  }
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
  if (auto status = work.signatures.discard(); !status) return status;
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
  if (auto status = evaluator_.kernel_scratch_.reserve_released(
          std::size_t{threads} * layout.bytes / sizeof(std::uint32_t)); !status) return status;
  auto* scratch = reinterpret_cast<std::uint8_t*>(evaluator_.kernel_scratch_.data());
  if (auto status = work.status.reserve_released((std::size_t{candidates} + 3) / 4); !status)
    return status;
  auto* proof_status = reinterpret_cast<std::uint8_t*>(work.status.data());
  // record_patterns gives every pattern slot the working arrays of one proof thread.
  const auto owner_count =
      std::min({kRoundPatterns, kMaxPatterns - work.pattern_count, threads});
  // The counters, then the pattern owners, then the stored patterns.
  constexpr std::size_t count_words = sizeof(ProofCounts) / sizeof(std::uint32_t) + 2;
  if (auto status = work.owners.reserve(count_words + kRoundPatterns); !status) return status;
  if (auto status = work.patterns.reserve(std::size_t{kMaxPatterns} * (1 + kFraigMaxLeaves));
      !status) return status;
  auto* counts = reinterpret_cast<ProofCounts*>(work.owners.data());
  auto* stored = work.owners.data() + count_words - 2;
  auto* merged = stored + 1;
  auto* owners = work.owners.data() + count_words;
  if (auto status = detail::check(cudaMemsetAsync(counts, 0, count_words * sizeof(std::uint32_t)),
                                  "clear proof counters"); !status) return status;
  if (auto status = detail::check(
          cudaMemsetAsync(owners, 0xff, kRoundPatterns * sizeof(std::uint32_t)),
          "clear pattern owners"); !status) return status;
  const ProofInput proof{g, a.level, representative, work.candidates.data(), candidates};
  prove_candidates<<<blocks(threads), kBlockSize>>>(proof, layout, scratch, proof_status, counts,
                                                   owners, owner_count);
  if (auto status = launched("prove_candidates"); !status) return status;
  if (owner_count) {
    record_patterns<<<blocks(owner_count), kBlockSize>>>(
        proof, layout, scratch, owners, owner_count,
        work.patterns.data() + std::size_t{work.pattern_count} * record_words, record_words,
        stored);
    if (auto status = launched("record_patterns"); !status) return status;
  }
  std::uint32_t summary[count_words];
  if (auto status = detail::copy_and_wait(summary, counts, sizeof(summary),
                                          cudaMemcpyDeviceToHost, nullptr); !status) return status;
  stats.proved = summary[1];
  stats.refuted = summary[2];
  stats.unknown = summary[3];
  stats.patterns = summary[count_words - 2];
  work.pattern_count += stats.patterns;
  if (auto status = lap(stats.prove_ns, "GPU proof"); !status) return status;

  // ---- the proved candidates, as a selection for the commit.
  if (!stats.proved) return {};
  constexpr auto record_size = sizeof(ReplacementRecord) / sizeof(std::uint32_t);
  if (auto status = evaluator_.selected_.reserve_released(
          std::size_t{stats.proved} * record_size + nodes + 1); !status) return status;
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
  fraig_->pattern_count = 0;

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

    if (stats.proved) {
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
              evaluator_.results_, scan_scratch_, next.storage_, view, result, &ranked_commit_);
          !status) return backend_error(status);
      evaluator_.selected_view_ = {};
      if (result.unresolved) return invalid("GPU commit could not resolve fraig merges");
      if (result.depth > max_depth || result.depth > old_depth)
        return invalid("fraig raised the depth");
      stats.merged = result.committed;
      next.set_resident(view, result.depth);
      if (result.ranked) ranked_commit_.seed_revision = next.revision_;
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
    // A round without a merge can still split classes for the next one.
    if (!stats.proved && !stats.patterns) break;
  }

  if (auto status = fraig_->discard(); !status) return backend_error(status);
  const auto ands = graphs_[current].view().node_count - graphs_[current].view().first_and;
  if (auto status = evaluator_.release_pass(ands >= detail::kSparseCandidateAnds); !status)
    return backend_error(status);
  published_ = current;
  return Snapshot{ands, graphs_[current].depth()};
}

}  // namespace aig::gpu
