#pragma once

#include <cstdint>

#include "aig/aig.hpp"

#ifdef __CUDACC__
#define AIG_DC_HD __host__ __device__
#else
#define AIG_DC_HD
#endif

namespace aig::dc_detail {

// Nodes of a support window, the cut's leaves included.
inline constexpr unsigned kSupportNodes = 64;
// Leaves of the support window. Simulation takes 2^(S-6) words per node.
inline constexpr unsigned kMinSupport = 6;
inline constexpr unsigned kMaxSupport = 16;
inline constexpr unsigned kDefaultSupport = 12;

AIG_DC_HD inline unsigned low_bit(std::uint64_t bits) {
#ifdef __CUDA_ARCH__
  return static_cast<unsigned>(__ffsll(static_cast<long long>(bits))) - 1;
#else
  return static_cast<unsigned>(__builtin_ctzll(bits));
#endif
}

// Scratch of satisfiable_rows: one simulation word per node plus the constant.
// Cut leaves a care set covers; a cut of refactor has at most 12.
inline constexpr unsigned kMaxCut = 12;

// Device kernels keep this in a buffer rather than their frame: the CUDA runtime reserves
// the largest frame for every thread the device can hold.
struct SupportScratch {
  NodeId ids[kSupportNodes];
  std::uint64_t value[kSupportNodes + 1];
  std::uint64_t seen[1u << (kMaxCut - 6)];
  std::uint16_t under[kSupportNodes];
  std::uint16_t fanins[kSupportNodes];
  std::uint8_t missing[kSupportNodes];
  std::uint8_t order[kSupportNodes];
  NodeId cut[kMaxCut];
  std::uint16_t group[kMaxCut];
  std::uint8_t cut_slot[kMaxCut];
};

// Truth table word of variable var < 6.
AIG_DC_HD inline std::uint64_t variable_word(unsigned var) {
  switch (var) {
    case 0: return 0xaaaaaaaaaaaaaaaaULL;
    case 1: return 0xccccccccccccccccULL;
    case 2: return 0xf0f0f0f0f0f0f0f0ULL;
    case 3: return 0xff00ff00ff00ff00ULL;
    case 4: return 0xffff0000ffff0000ULL;
    default: return 0xffffffff00000000ULL;
  }
}

// Satisfiability don't-cares of a cut. Grows a window below the n cut leaves (cut[i] is
// variable i of the cut's truth table) until it has `support` leaves, the cut leaves it has
// not expanded included (so support must exceed n for anything to grow), always expanding the
// leaf that adds the fewest new leaves (the higher one on ties), then simulates it over every
// assignment of those leaves. Row r of the cut is set in care[] when some assignment
// produces leaf values r. Every value the graph can give the cut leaves comes from some
// assignment of the support leaves, so a function that agrees with the root on the care rows
// is the root's function in the graph. care holds max(1, 2^(n-6)) words; for n < 6 the rows
// repeat across the word like a truth table. Returns false when every row is a care row.
//
// Graph needs fanin0, fanin1, level, first_and and before(a, b) (topological order).
template <class Graph>
AIG_DC_HD bool satisfiable_rows(const Graph& g, const NodeId* cut, unsigned n, unsigned support,
                                std::uint64_t* care, SupportScratch& s) {
  NodeId* ids = s.ids;
  std::uint8_t* missing = s.missing;
  // Cut leaves each node lies under. A node under two cut leaves makes them dependent; with
  // none the leaves have disjoint supports and every row occurs (a non-constant leaf takes
  // both values), so there is nothing to simulate.
  std::uint16_t* under = s.under;
  unsigned size = 0;
  std::uint64_t leaf = 0;
  bool shared = false;
  const auto find = [&](NodeId id) {
    unsigned i = 0;
    while (i < size && ids[i] != id) ++i;
    return i;
  };
  // Adds a leaf below the nodes in `from`, or records that it is shared.
  const auto add = [&](NodeId id, std::uint16_t from) {
    if (id == 0) return;
    if (const unsigned at = find(id); at != size) {
      shared |= (from & ~under[at]) != 0;
      under[at] |= from;
      return;
    }
    for (auto bits = leaf; bits; bits &= bits - 1) {
      const unsigned i = low_bit(bits);
      missing[i] -= unsigned((g.fanin0[ids[i]] >> 1) == id) + unsigned((g.fanin1[ids[i]] >> 1) == id);
    }
    unsigned extra = 0;
    if (id >= g.first_and) {
      for (const NodeId x : {g.fanin0[id] >> 1, g.fanin1[id] >> 1}) extra += x != 0 && find(x) == size;
    }
    missing[size] = static_cast<std::uint8_t>(extra);
    under[size] = from;
    leaf |= std::uint64_t{1} << size;
    ids[size++] = id;
  };
  for (unsigned i = 0; i < n; ++i) add(cut[i], static_cast<std::uint16_t>(1u << i));
  unsigned leaves = 0;
  for (auto bits = leaf; bits; bits &= bits - 1) ++leaves;
  bool grown = false;
  for (;;) {
    unsigned best = size, cost = 3;
    for (auto bits = leaf; bits; bits &= bits - 1) {
      const unsigned i = low_bit(bits);
      if (ids[i] < g.first_and) continue;
      const unsigned extra = missing[i];
      if (best == size || extra < cost ||
          (extra == cost && g.level[ids[i]] > g.level[ids[best]])) {
        cost = extra;
        best = i;
      }
    }
    if (best == size || leaves - 1 + cost > support || size + cost > kSupportNodes) break;
    const NodeId id = ids[best];
    leaf &= ~(std::uint64_t{1} << best);
    grown = true;
    const unsigned before = size;
    add(g.fanin0[id] >> 1, under[best]);
    add(g.fanin1[id] >> 1, under[best]);
    leaves += size - before;
    --leaves;
  }
  if (!grown || !shared) return false;
  // Topological order of the expanded nodes and their fanin slots.
  std::uint8_t* order = s.order;
  std::uint16_t* fanins = s.fanins;
  unsigned internal = 0;
  for (unsigned i = 0; i < size; ++i) {
    if ((leaf >> i) & 1u) continue;
    unsigned pos = internal++;
    while (pos > 0 && g.before(ids[i], ids[order[pos - 1]])) {
      order[pos] = order[pos - 1];
      --pos;
    }
    order[pos] = static_cast<std::uint8_t>(i);
    const Lit a = g.fanin0[ids[i]], b = g.fanin1[ids[i]];
    fanins[i] = static_cast<std::uint16_t>(((find(a >> 1) << 1) | (a & 1u)) |
                                           (((find(b >> 1) << 1) | (b & 1u)) << 8));
  }
  // Cut leaves under a common node depend on each other. Leaves in different groups have
  // disjoint supports, so the care set is the product of the groups' care sets: each group is
  // simulated over its own support leaves only, and a group of one leaf has no don't-cares.
  std::uint16_t* group = s.group;
  for (unsigned i = 0; i < n; ++i) group[i] = static_cast<std::uint16_t>(1u << i);
  for (unsigned j = 0; j < size; ++j) {
    std::uint16_t joined = 0;
    for (unsigned bits = under[j]; bits; bits &= bits - 1) joined |= group[low_bit(bits)];
    for (unsigned bits = joined; bits; bits &= bits - 1) group[low_bit(bits)] = joined;
  }
  const auto deposit = [](unsigned value, unsigned mask) {
    unsigned out = 0;
    for (; mask; mask &= mask - 1, value >>= 1) out |= (value & 1u) ? (mask & (0u - mask)) : 0u;
    return out;
  };
  const unsigned all_rows = 1u << n;
  bool any = false;
  std::uint64_t* value = s.value;
  std::uint64_t* seen = s.seen;
  for (unsigned first = 0; first < n; ++first) {
    const unsigned members = group[first];
    if (low_bit(members) != first || (members & (members - 1)) == 0) continue;
    std::uint64_t mine = 0;  // window leaves of this group
    for (auto bits = leaf; bits; bits &= bits - 1) {
      const unsigned i = low_bit(bits);
      if (under[i] & members) mine |= std::uint64_t{1} << i;
    }
    unsigned inputs = 0, k = 0;
    for (auto bits = mine; bits; bits &= bits - 1) ++inputs;
    std::uint8_t* cut_slot = s.cut_slot;
    for (unsigned bits = members; bits; bits &= bits - 1) cut_slot[k++] = static_cast<std::uint8_t>(low_bit(bits));
    const unsigned seen_words = k <= 6 ? 1 : 1u << (k - 6);
    const std::uint64_t full = k >= 6 ? ~std::uint64_t{0} : (std::uint64_t{1} << (1u << k)) - 1;
    for (unsigned i = 0; i < seen_words; ++i) seen[i] = 0;
    const unsigned words = inputs <= 6 ? 1 : 1u << (inputs - 6);
    const unsigned rows = inputs >= 6 ? 64 : 1u << inputs;
    bool complete = false;
    for (unsigned word = 0; word < words && !complete; ++word) {
      value[size] = 0;
      unsigned var = 0;
      for (auto bits = mine; bits; bits &= bits - 1, ++var) {
        value[low_bit(bits)] = var < 6 ? variable_word(var) : std::uint64_t{0} - ((word >> (var - 6)) & 1u);
      }
      for (unsigned t = 0; t < internal; ++t) {
        const unsigned i = order[t];
        if (!(under[i] & members)) continue;
        const unsigned pair = fanins[i];
        const auto a = value[(pair >> 1) & 0x7f] ^ (std::uint64_t{0} - (pair & 1u));
        const auto b = value[pair >> 9] ^ (std::uint64_t{0} - ((pair >> 8) & 1u));
        value[i] = a & b;
      }
      for (unsigned bit = 0; bit < rows; ++bit) {
        unsigned index = 0;
        for (unsigned i = 0; i < k; ++i) index |= unsigned((value[cut_slot[i]] >> bit) & 1u) << i;
        seen[index >> 6] |= std::uint64_t{1} << (index & 63);
      }
      complete = true;
      for (unsigned i = 0; i < seen_words && complete; ++i) complete = seen[i] == full;
    }
    if (complete) continue;
    if (!any) {
      for (unsigned i = 0; i < (n <= 6 ? 1u : 1u << (n - 6)); ++i) care[i] = ~std::uint64_t{0};
      any = true;
    }
    // Clear every row of the cut whose values on this group never occur.
    const unsigned others = (all_rows - 1) & ~members;
    unsigned free_count = 0;
    for (unsigned bits = others; bits; bits &= bits - 1) ++free_count;
    for (unsigned q = 0; q < (1u << k); ++q) {
      if ((seen[q >> 6] >> (q & 63)) & 1u) continue;
      const unsigned base = deposit(q, members);
      for (unsigned o = 0; o < (1u << free_count); ++o) {
        const unsigned r = base | deposit(o, others);
        care[r >> 6] &= ~(std::uint64_t{1} << (r & 63));
      }
    }
  }
  if (!any) return false;
  if (n < 6) {
    care[0] &= (std::uint64_t{1} << (1u << n)) - 1;
    for (unsigned k = n; k < 6; ++k) care[0] |= care[0] << (1u << k);
  }
  return true;
}

}  // namespace aig::dc_detail

#undef AIG_DC_HD
