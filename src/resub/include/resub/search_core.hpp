#pragma once

#include <cstdint>

#include "aig/aig.hpp"
#include "resub/search.hpp"

#if defined(__CUDACC__)
#define AIG_RESUB_HD __host__ __device__
#else
#define AIG_RESUB_HD
#endif

namespace aig::resub_detail {

inline constexpr std::uint32_t kMaxWindowAnds = 48;
inline constexpr std::uint32_t kMaxLeaves = 12;
inline constexpr std::uint32_t kMaxDivisors = 96;
inline constexpr std::uint32_t kMaxWindowNodes = kMaxWindowAnds + kMaxLeaves + kMaxDivisors;
inline constexpr std::uint32_t kSlots = 256;
static_assert(kMaxWindowNodes < kSlots);
// Every cone node is an expanded AND or a leaf, and gets its index before any side divisor.
inline constexpr std::uint32_t kMaxConeNodes = kMaxWindowAnds + kMaxLeaves;
// Reference counts saturate here. A window removes fewer references than this, so a
// saturated count stays above zero exactly when the full count does.
inline constexpr std::uint32_t kManyRefs = 255;
static_assert(2 * kMaxWindowAnds < kManyRefs);
// Rows of the fanout index longer than this are skipped when collecting side divisors and
// looking up existing gates, as ABC skips divisors with many fanouts.
inline constexpr std::uint32_t kMaxFanoutScan = 32;
// Fanout window of observability don't-cares. Each node takes two truth rows above the
// cone, which only side divisors fill later.
inline constexpr std::uint32_t kMaxOdcNodes = 48;
static_assert(kMaxConeNodes + 1 + 2 * kMaxOdcNodes <= kMaxWindowNodes + 1);

// Pair checks the sampled screen spends on the two-gate stage of one root before it leaves
// the root to the exact search. A screen thread that enumerates every pair of a large divisor
// set on one lane can outlast the rest of the kernel; the exact search splits that work over
// lanes. The bound decides only where a root is searched, never whether it is.
inline constexpr std::uint32_t kScreenPairTrials = 4096;
// Truth words per lane of the sampled screen. Two words with witness rows reject most
// candidates as well as four, at half the loads.
inline constexpr std::uint32_t kScreenWords = 2;

// Oriented from the node owning a CSR row to one of its AND users.
// Resub reserves two high bits of a node ID for replacement references,
// so a sibling literal and the polarity of this input fit in one word.
struct alignas(8) FanoutEdge {
  NodeId user;
  std::uint32_t inputs;

  AIG_RESUB_HD static std::uint32_t encode(Lit input, Lit sibling) {
    return (sibling << 1) | (input & 1u);
  }
  AIG_RESUB_HD static FanoutEdge make(NodeId user, Lit input, Lit sibling) {
    return {user, encode(input, sibling)};
  }
  AIG_RESUB_HD Lit sibling() const { return inputs >> 1; }
  AIG_RESUB_HD bool inverted() const { return (inputs & 1u) != 0; }
};

struct GraphView {
  const Lit* fanin0;
  const Lit* fanin1;
  const std::uint32_t* fanout;
  const std::uint32_t* level;
  const std::uint32_t* rev_level;
  const std::uint32_t* fanout_begin;
  const FanoutEdge* fanout_edges;
  NodeId first_and;
  NodeId node_count;
  // A follow-up round of a device pass: IDs are no longer topological but levels still
  // fall along every edge, there are no reverse levels, and a replacement needs positive
  // gain and a level no higher than its root.
  bool follow_up = false;

  AIG_RESUB_HD std::uint32_t fanout_limit() const { return kMaxFanoutScan; }
  // Whether a precedes b in a topological order.
  AIG_RESUB_HD bool before(NodeId a, NodeId b) const {
    if (!follow_up) return a < b;
    return level[a] != level[b] ? level[a] < level[b] : a < b;
  }
};

struct RootCandidate {
  std::int32_t gain;
  std::uint32_t new_level;
  Lit output;
  Lit ands[2][2];
  std::uint8_t n_local, n_own, n_prot;
  // When the replacement differs from the root off its care set: the n_zone fanout window
  // nodes after the n_own MFFC nodes in own, then the n_read side nodes its simulation read.
  std::uint8_t n_zone, n_read;
  bool exact;
  // A two-gate chain has at most three old operands across its two gates.
  NodeId own[kMaxWindowAnds], prot[3];
};

AIG_RESUB_HD inline std::uint32_t max_level(std::uint32_t a, std::uint32_t b) {
  return a > b ? a : b;
}

// Working arrays of one root search, kept in the caller's frame. The device kernels pass a
// store with the same accessors over a device buffer instead. Accessors are const so a
// search can read through a const window; the arrays are scratch, not state of the store.
struct FrameStore {
  struct WindowArrays {
    AIG_RESUB_HD explicit WindowArrays(FrameStore) {}
    AIG_RESUB_HD NodeId& id(std::uint32_t i) const { return id_[i]; }
    AIG_RESUB_HD std::uint8_t& slot(std::uint32_t i) const { return slot_[i]; }
    AIG_RESUB_HD std::uint8_t& inside(std::uint32_t i) const { return inside_[i]; }
    AIG_RESUB_HD std::uint8_t& leaf(std::uint32_t i) const { return leaf_[i]; }
    AIG_RESUB_HD std::uint8_t& fanin(std::uint32_t i, std::uint32_t side) const {
      return fanin_[i][side];
    }
    AIG_RESUB_HD std::uint8_t& remaining(std::uint32_t i) const { return remaining_[i]; }

   private:
    mutable NodeId id_[kMaxWindowNodes + 1];
    mutable std::uint8_t slot_[kSlots]{};
    mutable std::uint8_t inside_[kMaxWindowAnds];
    mutable std::uint8_t leaf_[kMaxLeaves];
    mutable std::uint8_t fanin_[kMaxConeNodes + 1][2];
    mutable std::uint8_t remaining_[kMaxConeNodes + 1];
  };

  template <std::uint32_t Words>
  struct MatchArrays {
    using List = std::uint16_t*;
    AIG_RESUB_HD explicit MatchArrays(FrameStore) {}
    AIG_RESUB_HD std::uint64_t& truth(std::uint32_t i, std::uint32_t word) const {
      return truth_[i][word];
    }
    AIG_RESUB_HD std::uint8_t& divisor(std::uint32_t i) const { return divisor_[i]; }
    AIG_RESUB_HD List unates(std::uint32_t phase) const { return unates_[phase]; }
    AIG_RESUB_HD List factors() const { return factors_; }
    AIG_RESUB_HD std::uint32_t& sample(std::uint32_t i) const { return sample_[i]; }

   private:
    mutable std::uint64_t truth_[kMaxWindowNodes + 1][Words];
    mutable std::uint32_t sample_[kMaxWindowNodes + 1];
    mutable std::uint8_t divisor_[kMaxDivisors];
    mutable std::uint16_t unates_[2][kMaxDivisors], factors_[kMaxDivisors];
  };
};

template <class Store>
struct Window : Store::WindowArrays {
  // Index zero stands for an absent node and doubles as the constant.
  using Store::WindowArrays::fanin;
  using Store::WindowArrays::id;
  using Store::WindowArrays::inside;
  using Store::WindowArrays::leaf;
  using Store::WindowArrays::remaining;
  using Store::WindowArrays::slot;
  std::uint32_t nodes = 0, ni = 0, nl = 0;

  // Only cone nodes can be removed. Side divisors can have indices
  // above bit 63 and are never part of the MFFC.
  static_assert(kMaxConeNodes < 64);
  std::uint64_t removed = 0;
  AIG_RESUB_HD bool in_mffc(std::uint32_t index) const {
    return index < 64 && ((removed >> index) & 1u);
  }

  AIG_RESUB_HD explicit Window(Store store) : Store::WindowArrays(store) { remaining(0) = 0; }

  // Simulation is finished before the two-gate search. Reuse its fanin
  // bytes first for packed one-gate unates or, with a two-gate budget,
  // for the window indices eligible for the inverted inner AND.
  AIG_RESUB_HD std::uint8_t& inner_index(std::uint32_t i) const {
    static_assert(kMaxDivisors <= 2 * (kMaxConeNodes + 1));
    return fanin(i / 2, i % 2);
  }

  // An empty hash bucket rules out a node. A hit still needs the full ID
  // check in probe, including any collisions with other window entries.
  std::uint64_t occupied = 0;
  AIG_RESUB_HD static std::uint64_t bit(NodeId n) {
    return std::uint64_t{1} << ((n * 0x9e3779b9u) >> 26);
  }

  AIG_RESUB_HD std::uint32_t probe(NodeId n) const {
    auto s = (n * 0x9e3779b9u) >> 24;
    while (slot(s) != 0 && id(slot(s)) != n) s = (s + 1) & (kSlots - 1);
    return s;
  }
  AIG_RESUB_HD std::uint8_t find(NodeId n) const {
    return n && (occupied & bit(n)) ? slot(probe(n)) : 0;
  }
  AIG_RESUB_HD std::uint8_t add(NodeId n) {
    const auto s = probe(n);
    if (slot(s) == 0) {
      occupied |= bit(n);
      id(++nodes) = n;
      slot(s) = static_cast<std::uint8_t>(nodes);
    }
    return slot(s);
  }

  AIG_RESUB_HD void build(GraphView g, NodeId root, std::uint32_t max_leaves,
                          bool preserve_levels = false) {
    // A new leaf always gets a larger index than every earlier leaf.
    // Visit set bits in order to preserve tie breaks and truth variables.
    std::uint64_t leaves = 1ULL << add(root);
    auto expandable = leaves;
    nl = 1;
    const auto first = [](std::uint64_t mask) {
#ifdef __CUDA_ARCH__
      return static_cast<std::uint8_t>(__ffsll(mask) - 1);
#else
      return static_cast<std::uint8_t>(__builtin_ctzll(mask));
#endif
    };
    while (ni < kMaxWindowAnds) {
      std::uint32_t chosen = 0, cost = 3, best_rank = 0, best_level = 0;
      std::uint64_t seen = 0;
      // Fetch two leaves together, then rank them in insertion order.
      // Reuse the first address for a missing partner and ignore its copy.
      for (auto todo = expandable; todo;) {
        const auto ix = first(todo);
        todo &= todo - 1;
        const bool pair = todo != 0;
        const auto iy = pair ? first(todo) : ix;
        todo &= todo - 1;
        const auto x = id(ix), y = id(iy);
        const auto ax = lit_id(g.fanin0[x]), bx = lit_id(g.fanin1[x]);
        const auto ay = lit_id(g.fanin0[y]), by = lit_id(g.fanin1[y]);
        const auto lx = g.level[x], ly = g.level[y];
        const auto fx = g.fanout[x], fy = g.fanout[y];
#if defined(__CUDACC__)
#pragma unroll
#endif
        for (unsigned side = 0; side < 2; ++side) {
          if (side && !pair) break;
          const auto i = side ? iy : ix;
          const auto a = side ? ay : ax, b = side ? by : bx;
          const auto level = side ? ly : lx, refs = side ? fy : fx;
          const auto next = std::uint32_t{a != 0 && find(a) == 0} +
                            std::uint32_t{b != 0 && b != a && find(b) == 0};
          if (nl - 1 + next > max_leaves) continue;
          // Break ties by level until four leaves are exposed, so a single
          // user near the root cannot pull the cut down one branch too soon.
          // Sharing an input can let the other branch expand for free. A
          // single-user node is easier to reclaim. Hash collisions only affect
          // priority. Keep level priority under -l and for wide cuts.
          std::uint32_t rank = 0;
          if (!preserve_levels && max_leaves <= 8 && nl >= 4 && next == 2) {
            const auto inputs = bit(a) | bit(b);
            rank = ((seen & inputs) ? 2u : 0u) + (refs == 1);
            seen |= inputs;
          }
          if (next < cost ||
              (next == cost && (rank > best_rank ||
                                (rank == best_rank && level > best_level)))) {
            best_rank = rank;
            best_level = level;
            chosen = i;
            cost = next;
          }
        }
      }
      if (!chosen) break;
      const auto index = static_cast<std::uint8_t>(chosen);
      const auto n = id(index);
      leaves ^= 1ULL << index;
      expandable ^= 1ULL << index;
      --nl;
      for (std::uint32_t i = 0; i < 2; ++i) {
        const auto lit = i == 0 ? g.fanin0[n] : g.fanin1[n];
        const auto before = nodes;
        const auto fi = lit_id(lit) == 0 ? std::uint8_t{0} : add(lit_id(lit));
        if (nodes != before) {
          remaining(fi) = kManyRefs;
          leaves |= 1ULL << fi;
          if (lit_id(lit) >= g.first_and) expandable |= 1ULL << fi;
          ++nl;
        }
        fanin(index, i) = static_cast<std::uint8_t>((fi << 1) | (lit & 1u));
      }
      remaining(index) =
          static_cast<std::uint8_t>(g.fanout[n] < kManyRefs ? g.fanout[n] : kManyRefs);
      // Expansion is driven by reconvergence. Simulation needs topology.
      auto i = ni++;
      while (i != 0 && g.before(n, id(inside(i - 1)))) {
        inside(i) = inside(i - 1);
        --i;
      }
      inside(i) = index;
    }
    for (std::uint32_t i = 0; leaves; ++i, leaves &= leaves - 1) leaf(i) = first(leaves);
  }

  // Internal entries with no remaining references belong to the MFFC.
  // Leaves have sentinel reference counts so the deleted cone stops at the cut.
  AIG_RESUB_HD std::uint32_t mffc() {
    std::uint32_t count = 0;
    // Build always expands the AND root first, even at the minimum cut size.
    remaining(inside(ni - 1)) = 0;
    for (auto i = ni; i != 0; --i) {
      const auto index = inside(i - 1);
      if (remaining(index) != 0) continue;
      removed |= 1ULL << index;
      ++count;
      const auto a = fanin(index, 0) >> 1, b = fanin(index, 1) >> 1;
      if (remaining(a) != 0) --remaining(a);
      if (remaining(b) != 0) --remaining(b);
    }
    return count;
  }
};

template <std::uint32_t Lanes>
AIG_RESUB_HD std::uint32_t lane() {
#if defined(__CUDA_ARCH__)
  return threadIdx.x % Lanes;
#else
  static_assert(Lanes == 1);
  return 0;
#endif
}

template <std::uint32_t Lanes>
AIG_RESUB_HD bool all_rows(bool condition) {
#if defined(__CUDA_ARCH__)
  if constexpr (Lanes > 1) {
    // Each subgroup shares a root and takes the same branches at every vote.
    static_assert(Lanes == 16 || Lanes == 32);
    constexpr auto mask = 0xffffffffu >> (32 - Lanes);
    const auto first_lane = (threadIdx.x % 32) & ~(Lanes - 1);
    return __all_sync(mask << first_lane, condition);
  }
#endif
  return condition;
}

// Calls body(j) in order for each j in [begin, end) that passes the cheap check `pass`,
// until body returns true, and returns whether it did. A lane group splits the checks over
// its lanes and runs the passing bodies together.
template <std::uint32_t Lanes, class Pass, class Body>
AIG_RESUB_HD bool for_each_passing(std::uint32_t begin, std::uint32_t end, Pass pass, Body body) {
#if defined(__CUDA_ARCH__)
  if constexpr (Lanes > 1) {
    constexpr auto group = 0xffffffffu >> (32 - Lanes);
    const auto first = (threadIdx.x % 32) & ~(Lanes - 1);
    for (auto base = begin; base < end; base += Lanes) {
      const auto j = base + lane<Lanes>();
      auto bits = (__ballot_sync(group << first, j < end && pass(j)) >> first) & group;
      while (bits != 0) {
        const auto t = static_cast<std::uint32_t>(__ffs(static_cast<int>(bits)) - 1);
        bits &= bits - 1;
        if (body(base + t)) return true;
      }
    }
    return false;
  } else
#endif
  {
    for (auto j = begin; j < end; ++j)
      if (pass(j) && body(j)) return true;
    return false;
  }
}

// Positions in a divisor or literal list, one bit each.
struct PositionMask {
  std::uint32_t bits[(kMaxDivisors + 31) / 32] = {};
  // Constant indices let the root kernel select and update the three words in registers.
  static_assert(kMaxDivisors == 96);
  AIG_RESUB_HD bool has(std::uint32_t i) const {
    const auto word = i < 32 ? bits[0] : i < 64 ? bits[1] : bits[2];
    return (word >> (i % 32)) & 1u;
  }
  AIG_RESUB_HD void set(std::uint32_t i) {
    const auto bit = 1u << (i % 32);
    if (i < 32) bits[0] |= bit;
    else if (i < 64) bits[1] |= bit;
    else bits[2] |= bit;
  }
  // Count unordered pairs with at least one marked position. There
  // are z * (n - z) mixed pairs and z * (z - 1) / 2 with both marked.
  // Only the first n positions can be marked.
  AIG_RESUB_HD std::uint32_t pair_count(std::uint32_t n) const {
    if (n < 2) return 0;
    std::uint32_t z = 0;
    for (const auto word : bits) {
#if defined(__CUDA_ARCH__)
      z += __popc(word);
#else
      z += static_cast<std::uint32_t>(__builtin_popcount(word));
#endif
    }
    return z * (2 * n - z - 1) / 2;
  }
};

// for_each_passing of one lane over the positions of `mask` only, in order.
template <class Pass, class Body>
AIG_RESUB_HD bool for_each_in(const PositionMask& mask, std::uint32_t begin, std::uint32_t end,
                              Pass pass, Body body) {
  for (auto w = begin / 32; w * 32 < end; ++w) {
    auto b = mask.bits[w];
    if (w == begin / 32) b &= ~0u << (begin % 32);
    while (b != 0) {
#if defined(__CUDA_ARCH__)
      const auto t = static_cast<std::uint32_t>(__ffs(static_cast<int>(b)) - 1);
#else
      const auto t = static_cast<std::uint32_t>(__builtin_ctz(b));
#endif
      b &= b - 1;
      const auto j = w * 32 + t;
      if (j >= end) return false;
      if (pass(j) && body(j)) return true;
    }
  }
  return false;
}

// The pair loop of one first member: every later position when `any`, otherwise only the
// positions of `mask`.
template <std::uint32_t Lanes, class Pass, class Body>
AIG_RESUB_HD bool pairs_from(bool any, const PositionMask& mask, std::uint32_t begin,
                             std::uint32_t end, Pass pass, Body body) {
  if (any) return for_each_passing<Lanes>(begin, end, pass, body);
  if constexpr (Lanes == 1) {
    return for_each_in(mask, begin, end, pass, body);
  } else {
    return for_each_passing<Lanes>(
        begin, end, [&](std::uint32_t j) { return mask.has(j) && pass(j); }, body);
  }
}

template <std::uint32_t Words, std::uint32_t Lanes, bool Sampled = false>
struct Truth {
  std::uint64_t word[Words];

  AIG_RESUB_HD Truth operator~() const {
    Truth result;
    for (std::uint32_t i = 0; i < Words; ++i) result.word[i] = ~word[i];
    return result;
  }

  AIG_RESUB_HD Truth operator&(const Truth& other) const {
    Truth result;
    for (std::uint32_t i = 0; i < Words; ++i) result.word[i] = word[i] & other.word[i];
    return result;
  }

  AIG_RESUB_HD Truth operator|(const Truth& other) const {
    Truth result;
    for (std::uint32_t i = 0; i < Words; ++i) result.word[i] = word[i] | other.word[i];
    return result;
  }

  AIG_RESUB_HD bool operator==(const Truth& other) const {
    bool same = true;
    for (std::uint32_t i = 0; i < Words; ++i) same &= word[i] == other.word[i];
    return all_rows<Lanes>(same);
  }

  AIG_RESUB_HD bool contains(const Truth& other, bool inverted = false) const {
    const auto phase = 0ULL - !inverted;
    bool covers = true;
    for (std::uint32_t i = 0; i < Words; ++i)
      covers &= ((word[i] ^ phase) & other.word[i]) == 0;
    return all_rows<Lanes>(covers);
  }

  AIG_RESUB_HD bool matches_and(const Truth& other, bool inverted, const Truth& expected) const {
    const auto phase = 0ULL - inverted;
    bool same = true;
    for (std::uint32_t i = 0; i < Words; ++i)
      same &= (word[i] & (other.word[i] ^ phase)) == expected.word[i];
    return all_rows<Lanes>(same);
  }

  // The same 32 rows of every table, gathered on every lane of a group. A pair of
  // divisors that overlaps a required-zero set on one of these rows overlaps it in the full
  // table, so the pair loops skip it without a full compare.
  AIG_RESUB_HD std::uint32_t sample() const {
    constexpr std::uint32_t kPer = 32 / Lanes;
    const auto l = lane<Lanes>();
    std::uint32_t part = 0;
    for (std::uint32_t k = 0; k < kPer; ++k) {
      const auto w = k % Words;
      const auto bit = (k * 13u + l * 7u + w * 29u) & 63u;
      part |= static_cast<std::uint32_t>((word[w] >> bit) & 1u) << k;
    }
#if defined(__CUDA_ARCH__)
    if constexpr (Lanes > 1) {
      constexpr auto mask = 0xffffffffu >> (32 - Lanes);
      const auto first = (threadIdx.x % 32) & ~(Lanes - 1);
      // Each lane contributes disjoint bits to the same sample.
      auto all = part << (l * kPer);
#if __CUDA_ARCH__ >= 800
      return __reduce_or_sync(mask << first, all);
#else
      for (unsigned delta = 1; delta < Lanes; delta *= 2)
        all |= __shfl_xor_sync(mask << first, all, delta, Lanes);
      return all;
#endif
    }
#endif
    return part;
  }

  AIG_RESUB_HD static Truth variable(std::uint32_t var) {
    const std::uint64_t vars[] = {0xaaaaaaaaaaaaaaaaULL, 0xccccccccccccccccULL,
                                  0xf0f0f0f0f0f0f0f0ULL, 0xff00ff00ff00ff00ULL,
                                  0xffff0000ffff0000ULL, 0xffffffff00000000ULL};
    Truth result;
    for (std::uint32_t i = 0; i < Words; ++i) {
      if constexpr (Sampled) {
        // Mix the leaves across rows so no group is kept at a single phase.
        auto bits = 0x9e3779b97f4a7c15ULL * (1 + var + i * kMaxLeaves);
        bits = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9ULL;
        bits = (bits ^ (bits >> 27)) * 0x94d049bb133111ebULL;
        bits ^= bits >> 31;
        // Include both extreme assignments and each of their one-bit neighbors.
        constexpr auto neighbors = (1ULL << (kMaxLeaves + 1)) - 1;
        const auto one_flip = 2ULL << var;
        result.word[i] = i < 2 ? (bits & ~neighbors) | (i ? neighbors ^ one_flip : one_flip) : bits;
      } else {
        const auto word_index = i * Lanes + lane<Lanes>();
        result.word[i] = var < 6 ? vars[var] : 0 - std::uint64_t{(word_index >> (var - 6)) & 1u};
      }
    }
    return result;
  }
};

template <class Store, std::uint32_t Words, std::uint32_t Lanes, bool Sampled>
struct Divisors : Store::template MatchArrays<Words> {
  using Arrays = typename Store::template MatchArrays<Words>;
  using Arrays::divisor;
  using Arrays::factors;
  using Arrays::unates;
  using List = typename Arrays::List;
  using Table = Truth<Words, Lanes, Sampled>;
  std::uint32_t count = 0;

  AIG_RESUB_HD explicit Divisors(Store store) : Arrays(store) {}

  AIG_RESUB_HD Table truth(std::uint32_t index) const {
    Table result;
    for (std::uint32_t i = 0; i < Words; ++i) result.word[i] = Arrays::truth(index, i);
    return result;
  }
  AIG_RESUB_HD void set_truth(std::uint32_t index, const Table& value) {
    for (std::uint32_t i = 0; i < Words; ++i) Arrays::truth(index, i) = value.word[i];
  }
  AIG_RESUB_HD Table phased(std::uint32_t index, bool inv) const {
    return inv ? ~truth(index) : truth(index);
  }
  // One-word tables compare as fast as their samples.
  static constexpr bool kUseSamples = Words * Lanes > 1;
  AIG_RESUB_HD std::uint32_t sampled(std::uint32_t index, bool inv) const {
    const auto bits = Arrays::sample(index);
    return inv ? ~bits : bits;
  }
  // Whether some row of `rows` is one in each of the n literals. No AND of two of them
  // is then zero on all of `rows`, so the pair loop over them can be skipped.
  AIG_RESUB_HD bool common_row(const Table& rows, List lits, std::uint32_t n) const {
    auto kept = rows;
    for (std::uint32_t i = 0; i < n; ++i) kept = kept & phased(lits[i] >> 1, lits[i] & 1u);
    return !(kept == Table{});
  }

  // Once constants are ruled out, both row sets are nonempty. The four
  // containment tests identify literal matches and unates of either phase
  // from one load of the truth table. Only unmatched divisors feed pairs.
  enum class Literal { none, positive, negative };
  AIG_RESUB_HD Literal classify(GraphView g, const Window<Store>& w, std::uint32_t i,
                                const Table& table, const Table& target, const Table& opposite,
                                std::uint32_t required, std::uint32_t budget,
                                std::uint32_t* counts) const {
    const bool on = table.contains(target), inv_on = table.contains(target, true);
    const bool off = table.contains(opposite), inv_off = table.contains(opposite, true);
    if (inv_on && off) return Literal::negative;
    if (on && inv_off) return Literal::positive;
    const auto index = divisor(i);
    if (!budget || g.level[w.id(index)] >= required) return Literal::none;
    if constexpr (kUseSamples) Arrays::sample(index) = table.sample();
    if (on || inv_on) unates(0)[counts[0]++] = static_cast<std::uint16_t>((index << 1) | inv_on);
    if (off || inv_off) {
      if (budget == 1) {
        // Only one list is allocated. A divisor position and its phase fit
        // in a byte, even when the window index needs all eight bits.
        static_assert(kMaxDivisors <= 128);
        w.inner_index(counts[1]++) = static_cast<std::uint8_t>((i << 1) | inv_off);
      } else {
        unates(1)[counts[1]++] = static_cast<std::uint16_t>((index << 1) | inv_off);
      }
    }
    return Literal::none;
  }

  // Positions in the divisor list, one bit each.
  using Mask = PositionMask;

  // Positions of the n literals that are zero on one row of `rows`, a row where many of them
  // are one. A pair of literals whose AND is zero on all of `rows` is zero on that row too,
  // so one of the two is in the set. The row comes from ANDing the literals into `rows` in
  // order, skipping any literal that would clear what is left. Without rows, every pair
  // qualifies and every position is returned.
  AIG_RESUB_HD Mask zeros_on_a_row(const Table& rows, List lits, std::uint32_t n) const {
    Mask zeros;
    auto kept = rows;
    for (std::uint32_t j = 0; j < n; ++j) {
      const auto next = kept & phased(lits[j] >> 1, lits[j] & 1u);
      // Kept only shrinks. Every surviving row is one in every accepted
      // literal and zero in every skipped literal. The group-wide emptiness
      // test gives all lanes the same mask, even when rows starts empty.
      if (next == Table{}) zeros.set(j);
      else kept = next;
    }
    return zeros;
  }

  // For C & !(A & B), both inner factors must vary on the target rows.
  // If A is always one there, B must be zero there. If A is always zero,
  // use A itself. In either case a factor F is zero on the target and one
  // on C & opposite, so C & !F would have matched in the one-gate search.
  // Its original-fanin veto cannot apply: if both fanins survived as
  // divisors, the MFFC would have size one and match_two would not run.
  //
  // The outer unates are a subsequence of the divisors. Remove their
  // indices regardless of polarity, preserving order, once for all choices of C.
  AIG_RESUB_HD std::uint32_t collect_inner(GraphView g, const Window<Store>& w,
                                           std::uint32_t max_level, List outer,
                                           std::uint32_t outer_count) const {
    std::uint32_t n = 0, cursor = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
      const auto index = divisor(i);
      if (cursor < outer_count && index == (outer[cursor] >> 1)) {
        ++cursor;
        continue;
      }
      if (g.level[w.id(index)] <= max_level) w.inner_index(n++) = index;
    }
    return n;
  }

  // Keep the factors covering required_rows and intersect them with clear
  // in the same pass. A surviving row rules out every pair.
  AIG_RESUB_HD std::uint32_t find_factors(const Table& required_rows, const Table& clear,
                                          const Window<Store>& w, std::uint32_t available,
                                          List out) const {
    std::uint32_t n = 0;
    auto kept = clear;
    // The screen already has just two words. Compare them directly instead
    // of loading a second, smaller sample for every outer literal.
    constexpr bool prefilter = kUseSamples && !Sampled;
    [[maybe_unused]] const auto rows = prefilter ? required_rows.sample() : 0;
    const auto append = [&](std::uint32_t index, const Table& table) {
      if (table.contains(required_rows)) {
        out[n++] = static_cast<std::uint16_t>(index << 1);
        kept = kept & table;
      } else if (table.contains(required_rows, true)) {
        out[n++] = static_cast<std::uint16_t>((index << 1) | 1u);
        kept = kept & ~table;
      }
    };
    if constexpr (Sampled) {
      // Issue several independent index and table loads before consuming any
      // result. Pad the tail with the first valid entry, then skip its copies.
      constexpr unsigned batch = 8;
      for (std::uint32_t j = 0; j < available; j += batch) {
        Table tables[batch];
        std::uint32_t indices[batch];
#if defined(__CUDACC__)
#pragma unroll
#endif
        for (unsigned k = 0; k < batch; ++k) {
          indices[k] = w.inner_index(j + k < available ? j + k : j);
          tables[k] = truth(indices[k]);
        }
#if defined(__CUDACC__)
#pragma unroll
#endif
        for (unsigned k = 0; k < batch; ++k)
          if (j + k < available) append(indices[k], tables[k]);
      }
    } else {
      for_each_passing<Lanes>(
          0, available,
          [&](std::uint32_t i) {
            if constexpr (prefilter) {
              const auto bits = Arrays::sample(w.inner_index(i));
              if ((rows & ~bits) != 0 && (rows & bits) != 0) return false;
            }
            return true;
          },
          [&](std::uint32_t i) {
            const std::uint32_t index = w.inner_index(i);
            append(index, truth(index));
            return false;
          });
    }
    return n < 2 || !(kept == Table{}) ? 0 : n;
  }

  // Leaf assignments under which the cone root is zero or one, for the sampled screen.
  // Rows of the sample that all agree on the root (a root that is rarely zero or rarely one)
  // or on a divisor would pass every check and send the root to the exact search.
  //
  // 64 traces run at once, one bit each: even traces require the root to be zero, odd ones
  // one. Requirements go from the root toward the leaves in reverse topological order. A node
  // required to be one requires both fanin literals to be one; a node required to be zero
  // requires one fanin literal to be zero, unless one already is, chosen by a hash of the
  // node and the trace when both are free. A trace that requires both values of a node
  // fails. Each successful trace forces the root value it requires, whatever the leaves
  // without a requirement are; those take hash bits. The masks live in the first two truth
  // words, which collect_cone writes over afterwards.
  static constexpr std::uint32_t kWitnesses = 2 * kScreenWords;
  AIG_RESUB_HD void witnesses(const Window<Store>& w, std::uint32_t* rows, bool* found) {
    static_assert(Words >= 2);
    constexpr std::uint64_t kEven = 0x5555555555555555ULL;
    const auto zero = [&](std::uint32_t i) -> std::uint64_t& { return Arrays::truth(i, 0); };
    const auto one = [&](std::uint32_t i) -> std::uint64_t& { return Arrays::truth(i, 1); };
    const auto mix = [](std::uint64_t x) {
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
      x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
      return x ^ (x >> 31);
    };
    for (std::uint32_t i = 0; i <= w.nodes; ++i) zero(i) = one(i) = 0;
    zero(0) = ~0ULL;  // the constant
    const auto root = w.inside(w.ni - 1);
    zero(root) = kEven;
    one(root) = ~kEven;
    std::uint64_t failed = 0;
    for (auto i = w.ni; i != 0; --i) {
      const auto index = w.inside(i - 1);
      const auto must_one = one(index), must_zero = zero(index);
      failed |= must_one & must_zero;
      const auto fa = w.fanin(index, 0), fb = w.fanin(index, 1);
      const std::uint32_t na = fa >> 1u, nb = fb >> 1u;
      // Traces in which a literal is required to be zero, or one.
      const auto lit_zero = [&](std::uint8_t lit) { return (lit & 1u) ? one(lit >> 1) : zero(lit >> 1); };
      const auto require = [&](std::uint8_t lit, std::uint64_t traces, bool value) {
        ((lit & 1u) == value ? zero(lit >> 1) : one(lit >> 1)) |= traces;
      };
      require(fa, must_one, true);
      require(fb, must_one, true);
      const auto open = must_zero & ~must_one & ~lit_zero(fa) & ~lit_zero(fb);
      if (open == 0) continue;
      const auto free_a = ~(zero(na) | one(na)), free_b = ~(zero(nb) | one(nb));
      const auto pick = mix(0x9e3779b97f4a7c15ULL * (index + 1));
      const auto to_a = open & free_a & (pick | ~free_b);
      const auto to_b = open & ~to_a & free_b;
      failed |= open & ~free_a & ~free_b;
      require(fa, to_a, false);
      require(fb, to_b, false);
    }
    failed |= one(0);
    for (std::uint32_t i = 0; i < w.nl; ++i) failed |= zero(w.leaf(i)) & one(w.leaf(i));
    // Up to kWitnesses / 2 successful traces of each root value, in trace order.
    std::uint32_t taken[2] = {};
    for (std::uint32_t k = 0; k < kWitnesses; ++k) found[k] = false;
    for (auto ok = ~failed; ok != 0; ok &= ok - 1) {
#ifdef __CUDA_ARCH__
      const auto t = static_cast<std::uint32_t>(__ffsll(static_cast<long long>(ok)) - 1);
#else
      const auto t = static_cast<std::uint32_t>(__builtin_ctzll(ok));
#endif
      const auto value = t & 1u;
      if (taken[value] == kWitnesses / 2) continue;
      const auto k = 2 * taken[value]++ + value;
      const auto fill = mix(0xd1b54a32d192ed03ULL * (t + 1));
      std::uint32_t row = 0;
      for (std::uint32_t i = 0; i < w.nl; ++i) {
        const auto leaf = w.leaf(i);
        const auto bit = (one(leaf) >> t) & 1u ? 1u
                         : (zero(leaf) >> t) & 1u ? 0u
                                                  : static_cast<std::uint32_t>((fill >> i) & 1u);
        row |= bit << i;
      }
      rows[k] = row;
      found[k] = true;
    }
  }

  AIG_RESUB_HD void collect_cone(GraphView g, const Window<Store>& w, std::uint32_t required) {
    [[maybe_unused]] std::uint32_t rows[kWitnesses] = {};
    [[maybe_unused]] bool found[kWitnesses] = {};
    if constexpr (Sampled) {
      static_assert(Words == kScreenWords);
      witnesses(w, rows, found);
    }
    set_truth(0, {});
    for (std::uint32_t i = 0; i < w.nl; ++i) {
      const auto index = w.leaf(i);
      auto table = Table::variable(i);
      if constexpr (Sampled) {
        // Each word holds a witness of each phase and their one-leaf neighbors
        // at rows 16 and 48, leaving the extreme assignments undisturbed.
        for (std::uint32_t k = 0; k < kWitnesses; ++k) {
          if (!found[k]) continue;
          const auto base = 32 * (k & 1u) + 16;
          const auto bit = std::uint64_t{(rows[k] >> i) & 1u};
          const auto mask = ((std::uint64_t{1} << (w.nl + 1)) - 1) << base;
          const auto bits = (bit != 0 ? mask : 0) ^ (std::uint64_t{2} << (base + i));
          auto& word = table.word[k >> 1];
          word = (word & ~mask) | bits;
        }
      }
      set_truth(index, table);
      if (g.level[w.id(index)] <= required) divisor(count++) = index;
    }
    for (std::uint32_t i = 0; i < w.ni; ++i) {
      const auto index = w.inside(i);
      const auto n = w.id(index);
      const auto a = w.fanin(index, 0), b = w.fanin(index, 1);
      set_truth(index, phased(a >> 1, a & 1u) & phased(b >> 1, b & 1u));
      if (!w.in_mffc(index) && g.level[n] <= required) divisor(count++) = index;
    }
  }

  AIG_RESUB_HD void collect_sides(GraphView g, Window<Store>& w, std::uint32_t required) {
    if (g.fanout_begin == nullptr) return;
    constexpr auto capacity = kMaxDivisors;
    const auto fanout_limit = g.fanout_limit();
    // Each original divisor feeds at least one AND in the cone. A row
    // with only that edge cannot add a side divisor. New divisors may
    // lead to another new node even with just one edge.
    const auto cone_count = count;
    for (std::uint32_t i = 0; i < count && count < capacity; ++i) {
      const std::uint32_t index = divisor(i);
      const auto n = w.id(index);
      const auto begin = g.fanout_begin[n], end = g.fanout_begin[n + 1];
      if (end - begin > fanout_limit || (i < cone_count && end - begin < 2)) continue;
      for (auto j = begin; j < end && count < capacity; ++j) {
        const auto edge = g.fanout_edges[j];
        const auto next = edge.user, side = edge.sibling();
        const auto sibling = w.find(lit_id(side));
        // Node zero is a known constant. Other inputs need a truth table
        // and must stay outside the MFFC (including the root).
        if (lit_id(side) != 0 && (sibling == 0 || w.in_mffc(sibling))) continue;
        if (g.level[next] > required) continue;
        // add also returns the existing index. Probe the window only once.
        const auto before = w.nodes;
        const auto added = w.add(next);
        if (w.nodes == before) continue;
        set_truth(added, phased(index, edge.inverted()) & phased(sibling, lit_is_complement(side)));
        divisor(count++) = added;
      }
    }
  }

  // Rows on which flipping the root can change a node outside its fanout window, the
  // fanout up to `levels` levels above the root (ABC resub -F). A window node is an output
  // when it has a reference outside the window; the others are read only inside it. Side
  // inputs of the window are expanded toward the cone while room is left. What remains
  // unexpanded is unknown on every row, and cannot flip with the root when the window
  // holds its whole fanout up to the level bound or when it is not above the root.
  // Each simulated node keeps two rows: known and value. A known row is the same constant
  // for both root values; an unknown row with value one may differ between them.
  // Runs before collect_sides and keeps its rows above the cone. Clears the don't-care
  // rows from both `on` and `off` and returns whether there were any. If so, writes the
  // window and then the expanded side nodes to zone, each in topological order.
  AIG_RESUB_HD bool observability(GraphView g, Window<Store>& w, NodeId root,
                                  std::uint32_t levels, std::uint32_t capacity, NodeId* zone,
                                  std::uint32_t& zone_count, std::uint32_t& read_count, Table& on,
                                  Table& off) {
    static_assert(kMaxOdcNodes <= 64);
    zone_count = read_count = 0;
    if (g.fanout_begin == nullptr || capacity == 0) return false;
    const auto fanout_limit = g.fanout_limit();
    const auto limit = g.level[root] + levels;
    // Every reference is an AND that the fanout index lists.
    const auto listed = [&](NodeId v) {
      const auto size = g.fanout_begin[v + 1] - g.fanout_begin[v];
      return size == g.fanout[v] && size <= fanout_limit;
    };
    if (!listed(root)) return false;
    for (auto i = g.fanout_begin[root]; i < g.fanout_begin[root + 1]; ++i) {
      if (g.level[g.fanout_edges[i].user] > limit) return false;
    }
    // Window nodes follow the cone in the ID list and join its hash table, so one probe
    // tells a cone node, a window node (index base or above) and any other node apart.
    // Every insertion only fills an empty slot, so clearing the window slots in reverse
    // order restores the table of the cone for the side divisors.
    const auto base = w.nodes + 1;
    const auto cone_bits = w.occupied;
    std::uint32_t count = 0;
    const auto append = [&](NodeId v) {
      w.id(base + count) = v;
      w.slot(w.probe(v)) = static_cast<std::uint8_t>(base + count);
      w.occupied |= Window<Store>::bit(v);
      ++count;
    };
    const auto in_window = [&](NodeId v) { return w.find(v) >= base; };
    const auto restore = [&]() {
      for (auto j = count; j != 0; --j) w.slot(w.probe(w.id(base + j - 1))) = 0;
      w.occupied = cone_bits;
    };
    bool complete = true;
    for (std::uint32_t q = 0; q <= count; ++q) {
      const auto v = q == 0 ? root : w.id(base + q - 1);
      // Every reference of a node at the level bound is above it.
      if (q != 0 && g.level[v] >= limit) continue;
      const auto begin = g.fanout_begin[v], end = g.fanout_begin[v + 1];
      if (end - begin > fanout_limit) {
        complete = false;
        continue;
      }
      for (auto i = begin; i < end; ++i) {
        const auto u = g.fanout_edges[i].user;
        if (g.level[u] > limit || in_window(u)) continue;
        if (count == capacity) {
          // The root is not a window output, so every direct fanout must fit.
          if (q == 0) {
            restore();
            return false;
          }
          complete = false;
          continue;
        }
        append(u);
      }
    }
    // Outputs of the window, by position.
    std::uint64_t outputs = 0;
    const auto window = count;
    for (std::uint32_t j = 0; j < window; ++j) {
      const auto v = w.id(base + j);
      bool inner = g.level[v] < limit && listed(v);
      for (auto i = g.fanout_begin[v]; inner && i < g.fanout_begin[v + 1]; ++i)
        inner = in_window(g.fanout_edges[i].user);
      if (!inner) outputs |= std::uint64_t{1} << j;
    }
    // A node at or below the lowest leaf cannot depend on the cone.
    auto floor = g.level[root];
    for (std::uint32_t i = 0; i < w.nl; ++i) {
      const auto level = g.level[w.id(w.leaf(i))];
      if (level < floor) floor = level;
    }
    // Each fanin of a window node becomes a byte the simulation reads: the complement in
    // the high bit over a window position (kOdc + j), the root or an unknown input that
    // may flip with it, the constant, a cone index, or zero for a fixed unknown value.
    // The cone fanin bytes are free once the cone tables are built.
    constexpr std::uint8_t kFixed = 0, kConstant = 62, kFlips = 63, kOdc = 64;
    static_assert(kMaxConeNodes < kConstant && kOdc + kMaxOdcNodes <= 128);
    static_assert(kMaxOdcNodes <= kMaxConeNodes + 1, "window fanin bytes reuse the cone's");
    const auto encode = [&](Lit lit, bool expand) {
      const auto x = lit_id(lit);
      std::uint8_t code = kFixed;
      if (x == root) {
        code = kFlips;
      } else if (x == 0) {
        code = kConstant;
      } else if (const auto index = w.find(x); index != 0) {
        code = static_cast<std::uint8_t>(index >= base ? kOdc + index - base : index);
      } else {
        const auto level = g.level[x];
        if (expand && count < capacity && level > floor) {
          code = static_cast<std::uint8_t>(kOdc + count);
          append(x);
        } else if (!complete && level > g.level[root]) {
          code = kFlips;
        }
      }
      return static_cast<std::uint8_t>(code | (lit_is_complement(lit) << 7));
    };
    // Expand side inputs toward the cone while room is left. An input that is not added
    // here never is, so its code is final.
    std::uint32_t q = 0;
    for (; q < count && count < capacity; ++q) {
      const auto v = w.id(base + q);
      const auto a = g.fanin0[v], b = g.fanin1[v];
      w.fanin(q, 0) = encode(a, true);
      w.fanin(q, 1) = encode(b, true);
    }
    for (; q < count; ++q) {
      const auto v = w.id(base + q);
      w.fanin(q, 0) = encode(g.fanin0[v], false);
      w.fanin(q, 1) = encode(g.fanin1[v], false);
    }
    // Surely zero, surely one and possibly flipped rows of one word.
    struct Word {
      std::uint64_t zero, one, flip;
    };
    constexpr auto kAll = ~std::uint64_t{0};
    // Window positions with rows, and the words of the others, the same on every row.
    // Most of the window never reaches the cone and simulates without any table.
    std::uint64_t tables = 0, uniform_zero = 0, uniform_one = 0, uniform_flip = 0;
    const auto load = [&](std::uint8_t code, std::uint32_t word) {
      const auto c = code & 127u;
      Word r{0, 0, 0};
      if (c >= kOdc) {
        const auto j = c - kOdc;
        if ((tables >> j) & 1u) {
          const auto sure = Arrays::truth(base + 2 * j, word);
          const auto value = Arrays::truth(base + 2 * j + 1, word);
          r = {sure & ~value, sure & value, ~sure & value};
        } else {
          r = {0 - ((uniform_zero >> j) & 1u), 0 - ((uniform_one >> j) & 1u),
               0 - ((uniform_flip >> j) & 1u)};
        }
      } else if (c == kFlips) {
        r.flip = kAll;
      } else if (c == kConstant) {
        r.zero = kAll;
      } else if (c != kFixed) {
        const auto t = Arrays::truth(c, word);
        r = {~t, t, 0};
      }
      if (code >> 7) {
        const auto one = r.one;
        r.one = r.zero;
        r.zero = one;
      }
      return r;
    };
    const auto has_rows = [&](std::uint8_t code) {
      const auto c = code & 127u;
      return c >= kOdc ? ((tables >> (c - kOdc)) & 1u) != 0 : c != kFixed && c < kConstant;
    };
    const auto odc_bit = [&](std::uint8_t code) {
      const auto c = code & 127u;
      return c >= kOdc ? std::uint64_t{1} << (c - kOdc) : 0;
    };
    // A surely constant AND never flips, so the three cases stay disjoint.
    const auto gate = [](const Word& a, const Word& b, std::uint64_t& sure, std::uint64_t& value) {
      const auto sure_one = a.one & b.one;
      const auto flip = (a.flip & ~b.zero) | (b.flip & ~a.zero);
      sure = a.zero | b.zero | sure_one;
      value = sure_one | flip;
    };
    const auto simulate = [&](std::uint32_t j, std::uint8_t left, std::uint8_t right) {
      if (!has_rows(left) && !has_rows(right)) {
        std::uint64_t sure, value;
        gate(load(left, 0), load(right, 0), sure, value);
        const auto bit = std::uint64_t{1} << j;
        if (sure & ~value) uniform_zero |= bit;
        if (sure & value) uniform_one |= bit;
        if (~sure & value) uniform_flip |= bit;
        return;
      }
      tables |= std::uint64_t{1} << j;
      for (std::uint32_t word = 0; word < Words; ++word) {
        gate(load(left, word), load(right, word), Arrays::truth(base + 2 * j, word),
             Arrays::truth(base + 2 * j + 1, word));
      }
    };
    // Simulate each node once its window inputs are done. Side inputs were added after the
    // nodes reading them and the fanout window after the nodes it was reached from, so one
    // pass over the side inputs backward and the fanout window forward does most of them.
    const auto all = count == 64 ? kAll : (std::uint64_t{1} << count) - 1;
    std::uint64_t done = 0;
    const auto visit = [&](std::uint32_t j) {
      if ((done >> j) & 1u) return;
      const auto left = w.fanin(j, 0), right = w.fanin(j, 1);
      if ((odc_bit(left) | odc_bit(right)) & ~done) return;
      simulate(j, left, right);
      done |= std::uint64_t{1} << j;
    };
    while (done != all) {
      for (auto j = count; j != window; --j) visit(j - 1);
      for (std::uint32_t j = 0; j < window; ++j) visit(j);
    }
    restore();
    // The care rows are those where some output may flip.
    bool all_care = true;
    const bool flips = (outputs & ~tables & uniform_flip) != 0;
    for (std::uint32_t word = 0; word < Words; ++word) {
      std::uint64_t care = flips ? kAll : 0;
      for (auto rows = flips ? 0 : outputs & tables; rows; rows &= rows - 1) {
#ifdef __CUDA_ARCH__
        const auto j = static_cast<std::uint32_t>(__ffsll(static_cast<long long>(rows)) - 1);
#else
        const auto j = static_cast<std::uint32_t>(__builtin_ctzll(rows));
#endif
        care |= ~Arrays::truth(base + 2 * j, word) & Arrays::truth(base + 2 * j + 1, word);
      }
      on.word[word] &= care;
      off.word[word] &= care;
      all_care &= care == kAll;
    }
    const bool dc = !all_rows<Lanes>(all_care);
    if (!dc) return false;
    // The fanout window, then the side nodes the simulation read, each in topological order.
    const auto insert = [&](NodeId* list, std::uint32_t n, NodeId v) {
      auto k = n;
      while (k != 0 && g.before(v, list[k - 1])) {
        list[k] = list[k - 1];
        --k;
      }
      list[k] = v;
    };
    for (std::uint32_t j = 0; j < window; ++j) insert(zone, zone_count++, w.id(base + j));
    for (auto j = window; j < count; ++j)
      insert(zone + zone_count, read_count++, w.id(base + j));
    return true;
  }
};

struct Trial {
  Lit output;
  Lit ands[2][2];
  std::uint8_t n_local = 0;
  std::uint32_t level;
  // Equal to the root on every row, not only on its care rows.
  bool exact = true;

  AIG_RESUB_HD static bool matches(GraphView g, NodeId n, Lit a, Lit b) {
    const auto x = g.fanin0[n], y = g.fanin1[n];
    return (a == x && b == y) || (a == y && b == x);
  }

  template <class Store>
  AIG_RESUB_HD Lit gate(GraphView g, const Window<Store>& w, Lit a, Lit b) {
    const auto a_id = lit_id(a), b_id = lit_id(b);
    if (a_id < g.node_count && b_id < g.node_count && g.fanout_begin != nullptr) {
      const bool first = g.fanout[a_id] <= g.fanout[b_id];
      const auto small = first ? a_id : b_id;
      // The row identifies one input. The encoded word checks its
      // polarity and the entire other literal without reading the user.
      const auto inputs = FanoutEdge::encode(first ? a : b, first ? b : a);
      const auto begin = g.fanout_begin[small], end = g.fanout_begin[small + 1];
      if (end - begin <= g.fanout_limit()) {
        for (auto i = begin; i < end; ++i) {
          const auto edge = g.fanout_edges[i];
          if (edge.inputs != inputs) continue;
          const auto n = edge.user;
          const auto index = w.find(n);
          if (index != 0 && !w.in_mffc(index)) return make_lit(n);
        }
      }
    }
    ands[n_local][0] = a;
    ands[n_local][1] = b;
    return make_lit(g.node_count + n_local++);
  }
};

AIG_RESUB_HD inline void consider(const Trial& trial, std::uint32_t required,
                                 std::int32_t min_gain, bool& found, RootCandidate& best) {
  const std::int32_t gain = best.n_own - trial.n_local;
  if (gain < min_gain || trial.level > required) return;
  // On ties, a replacement exact on every row keeps its fanout window free for others.
  if (found && (gain < best.gain ||
                (gain == best.gain && (trial.level > best.new_level ||
                                       (trial.level == best.new_level &&
                                        (best.exact || !trial.exact))))))
    return;
  found = true;
  best.exact = trial.exact;
  best.gain = gain;
  best.new_level = trial.level;
  best.output = trial.output;
  best.n_local = trial.n_local;
  for (std::uint32_t i = 0; i < trial.n_local; ++i) {
    best.ands[i][0] = trial.ands[i][0];
    best.ands[i][1] = trial.ands[i][1];
  }
}

template <class Store, std::uint32_t Words, std::uint32_t Lanes, bool Sampled>
AIG_RESUB_HD void match_two(GraphView g, NodeId root, const Window<Store>& w,
                           std::uint32_t required, std::int32_t min_gain,
                           const Divisors<Store, Words, Lanes, Sampled>& divs,
                           const Truth<Words, Lanes, Sampled>& target,
                           const Truth<Words, Lanes, Sampled>& opposite, bool complement,
                           typename Divisors<Store, Words, Lanes, Sampled>::List outer,
                           std::uint32_t count, std::uint32_t exact_index,
                           bool& found, RootCandidate& best,
                           [[maybe_unused]] std::uint32_t& trials) {
  using Table = Truth<Words, Lanes, Sampled>;
  const Table zero{};
  if (count == 0) return;
  const auto available = divs.collect_inner(g, w, required - 2, outer, count);
  // Too deep to feed the inner gate.
  const auto deep = [&](std::uint16_t entry) { return g.level[w.id(entry >> 1)] > required - 2; };
  // AND-AND keeps an outer C only when no row of C & opposite is one in every later unate it
  // may pair with. One backward pass finds those outers from the ANDs of
  // all later unates and of the later ones that are not deep.
  typename Divisors<Store, Words, Lanes, Sampled>::Mask pairs;
  {
    auto all = ~zero, shallow = ~zero;
    for (auto k = count; k-- > 0;) {
      const auto table = divs.phased(outer[k] >> 1, outer[k] & 1u);
      const bool c_deep = deep(outer[k]);
      if ((table & opposite & (c_deep ? shallow : all)) == zero) pairs.set(k);
      all = all & table;
      if (!c_deep) shallow = shallow & table;
    }
  }
  for (std::uint32_t k = 0; k < count; ++k) {
    const auto ci = outer[k] >> 1;
    const auto c = make_lit(w.id(ci), outer[k] & 1u);
    const auto missing = divs.phased(ci, outer[k] & 1u) & opposite;
    const bool c_deep = deep(outer[k]);
    // On C's true rows, A & B must match the target for AND-AND or its
    // inverse for AND-OR. Both factors must cover every required true row.
    for (std::uint32_t phase = 0; phase < 2; ++phase) {
      const bool invert = phase != 0;
      const auto& keep = invert ? missing : target;
      const auto& clear = invert ? target : missing;
      const auto factors = divs.factors();
      [[maybe_unused]] const auto clear_rows = divs.kUseSamples ? clear.sample() : 0;
      std::uint32_t n = 0;
      if (invert) {
        n = divs.find_factors(keep, clear, w, available, factors);
        if (n == 0) continue;
      } else {
        if (!pairs.has(k)) continue;
        // In AND-AND, keep is the target for every outer divisor, and the three unates
        // play symmetric roles: each set is checked once, with C first in the outer list,
        // and every gate order is tried on a match. Only the outer gate's operand may be
        // deeper than required - 2, so a set holds at most one such unate.
        for (auto i = k + 1; i < count; ++i) {
          if (!c_deep || !deep(outer[i])) factors[n++] = outer[i];
        }
      }
      // Each factor outside `zeros` pairs only with those in it.
      const auto zeros = divs.zeros_on_a_row(clear, factors, n);
      if constexpr (Sampled) {
        // A hit and a budget overrun both request exact verification.
        // Charge the whole list once before looking at any of its pairs.
        trials += zeros.pair_count(n);
        if (trials > kScreenPairTrials) {
          found = true;
          return;
        }
      }
      for (std::uint32_t i = 0; i < n; ++i) {
        const bool any = zeros.has(i);
        const auto ai = factors[i] >> 1;
        const auto al = make_lit(w.id(ai), factors[i] & 1u);
        const auto a = divs.phased(ai, factors[i] & 1u) & clear;
        // In AND-AND, a deep A leaves room for no other deep unate.
        const bool a_deep = !invert && deep(factors[i]);
        [[maybe_unused]] const auto a_rows =
            divs.kUseSamples ? divs.sampled(ai, factors[i] & 1u) & clear_rows : 0;
        const auto pass = [&](std::uint32_t j) {
          if (a_deep && deep(factors[j])) return false;
          if constexpr (divs.kUseSamples) {
            return (a_rows & divs.sampled(factors[j] >> 1, factors[j] & 1u)) == 0;
          }
          return true;
        };
        const auto body = [&](std::uint32_t j) {
          const auto bi = factors[j] >> 1;
          if (!a.matches_and(divs.truth(bi), factors[j] & 1u, zero)) return false;
          const auto bl = make_lit(w.id(bi), factors[j] & 1u);
          bool exact = true;
          if (!Sampled && exact_index != 0) {
            auto value = divs.phased(ai, factors[i] & 1u) & divs.phased(bi, factors[j] & 1u);
            if (invert) value = ~value;
            value = value & divs.phased(ci, outer[k] & 1u);
            exact = (complement ? ~value : value) == divs.truth(exact_index);
          }
          // (x & y) & z, or its OR form.
          const auto build = [&](Lit x, Lit y, Lit z) {
            Trial trial;
            const auto inner = lit_not_cond(trial.gate(g, w, x, y), invert);
            if (Trial::matches(g, root, inner, z)) return;
            trial.output = lit_not_cond(trial.gate(g, w, inner, z), complement);
            const auto inner_level = 1 + max_level(g.level[lit_id(x)], g.level[lit_id(y)]);
            trial.level = 1 + max_level(inner_level, g.level[lit_id(z)]);
            trial.exact = exact;
            consider(trial, required, min_gain, found, best);
          };
          build(al, bl, c);
          if (!invert && !(Sampled && found)) {
            build(al, c, bl);
            build(bl, c, al);
          }
          return Sampled && found;
        };
        const auto stop = pairs_from<Lanes>(any, zeros, i + 1, n, pass, body);
        if (stop) return;
      }
    }
  }
}

// Odc compiles the don't-care window in. Without it, odc_levels is ignored.
template <class Store, std::uint32_t Words, std::uint32_t Lanes, bool Sampled = false,
          bool Odc = true>
AIG_RESUB_HD bool match(Store store, GraphView g, NodeId root, Window<Store>& w,
                       std::uint32_t required, std::int32_t min_gain, std::uint32_t max_new,
                       std::uint32_t odc_levels, RootCandidate& best) {
  using Table = Truth<Words, Lanes, Sampled>;
  Divisors<Store, Words, Lanes, Sampled> divs(store);
  divs.collect_cone(g, w, required);
  const auto root_index = w.find(root);
  // A replacement must be one on `target` rows and zero on `opposite` rows. Without
  // don't-cares the two cover every row.
  auto target = divs.truth(root_index);
  auto opposite = ~target;
  const Table zero{};
  // Nonzero while some row is a don't-care: the index of the root's full truth table.
  std::uint32_t exact_index = 0;
  best.n_zone = best.n_read = 0;
  best.exact = true;
  if constexpr (Odc) {
    if (odc_levels != 0) {
      std::uint32_t zone = 0, read = 0;
      const auto capacity = kMaxOdcNodes < kMaxWindowAnds - best.n_own
                                ? kMaxOdcNodes
                                : kMaxWindowAnds - best.n_own;
      if (divs.observability(g, w, root, odc_levels, capacity, best.own + best.n_own, zone,
                             read, target, opposite)) {
        exact_index = root_index;
        best.n_zone = static_cast<std::uint8_t>(zone);
        best.n_read = static_cast<std::uint8_t>(read);
      }
    }
  }
  const auto exact = [&](const Table& value) {
    return Sampled || exact_index == 0 || value == divs.truth(exact_index);
  };
  bool found = false;
  const bool is_zero = target == zero;
  if (is_zero || opposite == zero) {
    Trial trial;
    trial.output = is_zero ? kLitFalse : kLitTrue;
    trial.level = 0;
    trial.exact = exact(is_zero ? zero : ~zero);
    consider(trial, required, min_gain, found, best);
    return found;
  }
  divs.collect_sides(g, w, required);
  std::uint32_t counts[2] = {};
  const auto budget = best.n_own >= min_gain + 1 ? max_new : 0;
  for (std::uint32_t i = 0; i < divs.count; ++i) {
    const std::uint32_t idx = divs.divisor(i);
    const auto table = divs.truth(idx);
    const auto literal = divs.classify(g, w, i, table, target, opposite, required, budget, counts);
    if (literal == decltype(literal)::none) continue;
    const bool inv = literal == decltype(literal)::negative;
    Trial trial;
    trial.output = make_lit(w.id(idx), inv);
    trial.level = g.level[w.id(idx)];
    trial.exact = exact(inv ? ~table : table);
    consider(trial, required, min_gain, found, best);
    if constexpr (Sampled) {
      if (found) return true;
    }
  }
  if (found || !budget || !required) return found;

  for (std::uint32_t phase = 0; phase < 2; ++phase) {
    const auto& other = phase == 0 ? opposite : target;
    [[maybe_unused]] const auto other_rows = divs.kUseSamples ? other.sample() : 0;
    // Only the two-gate search needs both lists after this loop.
    const auto unate = divs.unates(max_new == 1 ? 0 : phase);
    const auto count = counts[phase];
    if (count < 2) continue;
    if (max_new == 1 && phase == 1) {
      for (std::uint32_t j = 0; j < count; ++j) {
        const auto entry = w.inner_index(j);
        unate[j] = static_cast<std::uint16_t>((divs.divisor(entry >> 1) << 1) | (entry & 1u));
      }
    }
    if (divs.common_row(other, unate, count)) continue;
    // As in match_two, each unate outside `zeros` pairs only with those in it.
    const auto zeros = divs.zeros_on_a_row(other, unate, count);
    for (std::uint32_t i = 0; i < count; ++i) {
      const bool any = zeros.has(i);
      const auto a = make_lit(w.id(unate[i] >> 1), unate[i] & 1u);
      const auto at = divs.phased(unate[i] >> 1, unate[i] & 1u);
      // Both unates cover t, so the AND matches when it clears every row of other.
      const auto blocked = at & other;
      [[maybe_unused]] const auto blocked_rows =
          divs.kUseSamples ? divs.sampled(unate[i] >> 1, unate[i] & 1u) & other_rows : 0;
      const auto pass = [&](std::uint32_t j) {
        if constexpr (divs.kUseSamples) {
          return (blocked_rows & divs.sampled(unate[j] >> 1, unate[j] & 1u)) == 0;
        }
        return true;
      };
      const auto body = [&](std::uint32_t j) {
        if (!blocked.matches_and(divs.truth(unate[j] >> 1), unate[j] & 1u, zero)) return false;
        const auto b = make_lit(w.id(unate[j] >> 1), unate[j] & 1u);
        if (Trial::matches(g, root, a, b)) return false;
        Trial trial;
        trial.output = lit_not_cond(trial.gate(g, w, a, b), phase != 0);
        trial.level = 1 + max_level(g.level[lit_id(a)], g.level[lit_id(b)]);
        if (!Sampled && exact_index != 0) {
          const auto value = at & divs.phased(unate[j] >> 1, unate[j] & 1u);
          trial.exact = exact(phase != 0 ? ~value : value);
        }
        consider(trial, required, min_gain, found, best);
        return Sampled && found;
      };
      const auto stop = pairs_from<Lanes>(any, zeros, i + 1, count, pass, body);
      if (stop) return true;
    }
  }
  if (found || max_new < 2 || best.n_own < min_gain + 2 || required < 2) return found;
  std::uint32_t trials = 0;
  for (std::uint32_t phase = 0; phase < 2; ++phase) {
    const auto& t = phase == 0 ? target : opposite;
    const auto& other = phase == 0 ? opposite : target;
    match_two(g, root, w, required, min_gain, divs, t, other, phase != 0, divs.unates(phase),
              counts[phase], Sampled ? 0 : exact_index, found, best, trials);
    if constexpr (Sampled) {
      if (found) return true;
    }
  }
  return found;
}

template <unsigned MaxLeaves = kMaxLeaves, unsigned Lanes = 1, bool Screen = false,
          class Store = FrameStore, bool Odc = true>
AIG_RESUB_HD inline bool search_root(GraphView g, NodeId root, std::uint32_t max_depth,
                                    const ResubSearchOptions& options, RootCandidate& out,
                                    bool* needs_exact = nullptr, Store store = {}) {
  if (g.fanout[root] == 0 || g.node_count >= (1u << 30)) return false;
  std::uint32_t required = g.level[root];
  if (!g.follow_up) {
    const std::uint64_t bound = static_cast<std::uint64_t>(max_depth) + 1;
    if (g.rev_level[root] > bound) return false;
    required = static_cast<std::uint32_t>(bound - g.rev_level[root]);
    if (options.preserve_levels && required > g.level[root]) required = g.level[root];
  }

  Window<Store> w(store);
  w.build(g, root, options.max_leaves, options.preserve_levels);
  out.n_own = static_cast<std::uint8_t>(w.mffc());
  const std::int32_t min_gain = options.zero_gain ? 0 : 1;
  if constexpr (Screen) {
    if (w.nl > 8) {
      // Restricting truth tables to common rows can only add possible matches.
      // Return the root for a full check without publishing the sampled candidate.
      *needs_exact = match<Store, kScreenWords, 1, true, Odc>(
          store, g, root, w, required, min_gain, options.max_new_nodes, options.odc_levels, out);
      return false;
    }
  }
  auto found = false;
  if (w.nl <= 6) {
    found = match<Store, 1, Lanes, false, Odc>(store, g, root, w, required, min_gain, options.max_new_nodes,
                                           options.odc_levels, out);
  } else if (w.nl <= 8) {
    constexpr auto words_per_lane = Lanes <= 4 ? 4 / Lanes : 1;
    found = match<Store, words_per_lane, Lanes, false, Odc>(store, g, root, w, required, min_gain,
                                                options.max_new_nodes, options.odc_levels, out);
  } else if constexpr (MaxLeaves > 8 && !Screen) {
    // A group wider than the truth table repeats assignments. Every
    // actual row still participates in the same containment tests.
    constexpr auto words_per_lane = Lanes > 16 ? 1 : 16 / Lanes;
    if (w.nl <= 10)
      found = match<Store, words_per_lane, Lanes, false, Odc>(store, g, root, w, required, min_gain,
                                              options.max_new_nodes, options.odc_levels, out);
    else if constexpr (MaxLeaves > 10)
      found = match<Store, 64 / Lanes, Lanes, false, Odc>(store, g, root, w, required, min_gain,
                                              options.max_new_nodes, options.odc_levels, out);
  }
  if (!found || lane<Lanes>() != 0) return false;
  if (out.exact) out.n_zone = out.n_read = 0;

  for (std::uint32_t i = 0, count = 0; i < w.ni; ++i) {
    const auto index = w.inside(i);
    if (w.in_mffc(index)) out.own[count++] = w.id(index);
  }
  out.n_prot = 0;
  const auto protect = [&](Lit lit) {
    const auto n = lit_id(lit);
    if (n == 0 || n >= g.node_count) return;
    std::uint32_t i = out.n_prot;
    while (i != 0 && out.prot[i - 1] > n) --i;
    if (i != 0 && out.prot[i - 1] == n) return;
    for (auto j = out.n_prot++; j > i; --j) out.prot[j] = out.prot[j - 1];
    out.prot[i] = n;
  };
  protect(out.output);
  for (std::uint32_t i = 0; i < out.n_local; ++i) {
    protect(out.ands[i][0]);
    protect(out.ands[i][1]);
  }
  return true;
}

}  // namespace aig::resub_detail

#undef AIG_RESUB_HD
