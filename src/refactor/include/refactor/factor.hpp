#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "aig/aig.hpp"
#include "refactor/options.hpp"

#ifdef __CUDACC__
#define AIG_REFACTOR_HD __host__ __device__
#else
#define AIG_REFACTOR_HD
#endif

namespace aig::refactor_detail {

inline constexpr unsigned kMaxLeaves = kRefactorMaxLeaves;
inline constexpr unsigned kMaxWords = 1u << (kMaxLeaves - 6);

// Element i of a per-thread array that device scratch interleaves with the arrays of the
// other lanes of its warp, so that the lanes' accesses to the same index share cache lines.
template <class T, unsigned Stride>
struct Strided {
  T* p;
  AIG_REFACTOR_HD T& operator[](std::size_t i) const { return p[i * Stride]; }
  AIG_REFACTOR_HD T& operator*() const { return *p; }
  AIG_REFACTOR_HD Strided operator+(std::size_t i) const { return {p + i * Stride}; }
  AIG_REFACTOR_HD operator Strided<const T, Stride>() const
    requires(!std::is_const_v<T>)
  { return {p}; }
};

// A pointer to an array whose consecutive elements lie Stride elements apart.
template <class T, unsigned Stride>
using Ptr = std::conditional_t<Stride == 1, T*, Strided<T, Stride>>;

namespace sop {

using Word = std::uint64_t;
using Cube = std::uint32_t;
inline constexpr unsigned kMaxCubes = 256;

// Cubes held as a pointer to their storage, which may be interleaved across lanes.
template <class Cubes>
struct CoverOf {
  static constexpr bool kFull = true;
  // Two bits per variable: 01 for a negated literal, 10 for a positive one.
  Cubes cubes;
  unsigned size = 0;

  // Past kMaxCubes only the count grows, so overflow() stays true.
  AIG_REFACTOR_HD void push(Cube cube) {
    if (size < kMaxCubes) cubes[size] = cube;
    ++size;
  }

  AIG_REFACTOR_HD bool overflow() const { return size > kMaxCubes; }
};

struct Cover : CoverOf<Cube[kMaxCubes]> {};

// Covers that hold kMaxCubes cubes, as opposed to smaller bounded covers with their own policy.
template <class Cubes>
concept FullCover = Cubes::kFull;

// A pending join of Factor::run.
struct Join {
  Lit left;
  unsigned offset;
  unsigned remainder;
  bool disjunction;
};
inline constexpr unsigned kMaxJoins = 2 * kMaxLeaves;

// Working storage for factoring one truth table of up to Words words.
template <unsigned Words = kMaxWords>
struct FactorScratch {
  Cover cover;
  Cube cubes[kMaxCubes];
  Join joins[kMaxJoins];
  Word inverse[Words], result[Words], words[3 * (Words - 1)];
};

// FactorScratch whose arrays lie Stride elements apart.
template <unsigned Stride>
struct FactorView {
  CoverOf<Ptr<Cube, Stride>> cover;
  Ptr<Cube, Stride> cubes;
  Ptr<Join, Stride> joins;
  Ptr<Word, Stride> inverse, result, words;
};

AIG_REFACTOR_HD inline unsigned first_bit(Cube bits) {
#ifdef __CUDA_ARCH__
  return static_cast<unsigned>(__ffs(static_cast<int>(bits))) - 1;
#else
  return static_cast<unsigned>(__builtin_ctz(bits));
#endif
}

AIG_REFACTOR_HD inline Word low_mask(unsigned var) {
  switch (var) {
    case 0: return 0x5555555555555555ULL;
    case 1: return 0x3333333333333333ULL;
    case 2: return 0x0f0f0f0f0f0f0f0fULL;
    case 3: return 0x00ff00ff00ff00ffULL;
    case 4: return 0x0000ffff0000ffffULL;
    default: return 0x00000000ffffffffULL;
  }
}

// With one variable left, a nonempty interval either allows the whole
// space or fixes one literal. Each cofactor repeats through the word.
template <class Cubes>
AIG_REFACTOR_HD inline Word isop_one(Word on, Word allowed, Cube prefix, Cubes& cover) {
  if (!on || cover.overflow()) return 0;
  if (allowed == ~Word{0}) {
    cover.push(prefix);
    return ~Word{0};
  }
  cover.push(prefix | ((on & 1u) ? 1u : 2u));
  return on;
}

// Solve the last two variables directly, in the same low, high, common
// order as the stack below. With fewer variables the cofactors coincide.
template <class Cubes>
AIG_REFACTOR_HD inline Word isop_two(Word on, Word allowed, Cube prefix, Cubes& cover) {
  const auto split = [](Word bits) {
    bits &= low_mask(1);
    return bits | (bits << 2);
  };
  const Word on0 = split(on), on1 = split(on >> 2);
  const Word dc0 = split(allowed), dc1 = split(allowed >> 2);
  const auto r0 = isop_one(on0 & ~dc1, dc0, prefix | 4u, cover);
  const auto r1 = isop_one(on1 & ~dc0, dc1, prefix | 8u, cover);
  const auto common = isop_one((on0 & ~r0) | (on1 & ~r1), dc0 & dc1, prefix, cover);
  return common | (r0 & low_mask(1)) | (r1 & ~low_mask(1));
}

// Morreale ISOP recurrence. Solve the two private cofactors before sharing
// the uncovered remainder. Each saved frame decreases the support bound.
// `Cubes` is Cover or any type with the same push() and overflow(): push() keeps counting
// past the capacity and overflow() reports that it did, so a smaller one stops at its own
// capacity instead of returning a truncated cover.
template <class Cubes>
AIG_REFACTOR_HD inline Word isop_word(Word on, Word allowed, unsigned vars, Cube prefix,
                                     Cubes& cover) {
  struct Frame {
    Word on0, on1, dc0, dc1, r0, r1;
    Cube prefix;
    unsigned var;
    unsigned next;
  };
  // The small bounded cover used by SOP balancing keeps its own push policy.
  constexpr unsigned direct = FullCover<Cubes> ? 2 : 0;
  Frame frames[6 - direct];
  unsigned pending = 0;
  while (true) {
    if (cover.overflow()) return 0;
    while (on && allowed != ~Word{0} && vars > direct) {
      const unsigned var = --vars;
      const unsigned shift = 1u << var;
      const Word mask = low_mask(var);
      const Word on_lo = on & mask, on_hi = (on >> shift) & mask;
      const Word dc_lo = allowed & mask, dc_hi = (allowed >> shift) & mask;
      const Word on0 = on_lo | (on_lo << shift), on1 = on_hi | (on_hi << shift);
      const Word dc0 = dc_lo | (dc_lo << shift), dc1 = dc_hi | (dc_hi << shift);
      // Both private cofactors are empty. Only their common request
      // can add cubes and its result is also the complete result.
      if (((on0 & ~dc1) | (on1 & ~dc0)) == 0) {
        on = on0 | on1;
        allowed = dc0 & dc1;
        continue;
      }
      frames[pending++] = {on0, on1, dc0, dc1, 0, 0, prefix, var, 0};
      prefix |= Cube{1} << (2 * var);
      on = on0 & ~dc1;
      allowed = dc0;
    }

    Word result = 0;
    if (on) {
      if constexpr (direct) {
        result = isop_two(on, allowed, prefix, cover);
      } else {
        cover.push(prefix);
        result = ~Word{0};
      }
    }
    if (cover.overflow()) return 0;

    while (pending) {
      auto& frame = frames[pending - 1];
      if (frame.next == 0) {
        frame.r0 = result;
        frame.next = 1;
        vars = frame.var;
        prefix = frame.prefix | (Cube{2} << (2 * frame.var));
        on = frame.on1 & ~frame.dc0;
        allowed = frame.dc1;
        if (on) break;
        result = 0;
      }
      if (frame.next == 1) {
        frame.r1 = result;
        frame.next = 2;
        vars = frame.var;
        prefix = frame.prefix;
        on = (frame.on0 & ~frame.r0) | (frame.on1 & ~frame.r1);
        allowed = frame.dc0 & frame.dc1;
        if (on) break;
        result = 0;
      }
      const Word mask = low_mask(frame.var);
      result |= (frame.r0 & mask) | (frame.r1 & ~mask);
      --pending;
    }
    if (!pending) return result;
  }
}

template <class ConstWords, class Words, class Cubes>
AIG_REFACTOR_HD inline void isop_words(ConstWords on, ConstWords allowed, Words result,
                                      unsigned vars, Cube prefix, Cubes& cover, Words scratch) {
  struct Request {
    ConstWords on;
    ConstWords allowed;
    Words result;
    Words scratch;
    unsigned vars;
    Cube prefix;
  };
  enum class Next : std::uint8_t { low, high, common, repeat };
  struct Frame {
    Request req;
    Next returned;
  };
  Frame frames[kMaxLeaves - 6];
  unsigned pending = 0;
  Request req{on, allowed, result, scratch, vars, prefix};
  while (true) {
    if (cover.overflow()) return;
    while (req.vars > 6) {
      const unsigned half = 1u << (req.vars - 7);
      Word present = 0, permitted = ~Word{0}, diff = 0;
      for (unsigned i = 0; i < half; ++i) {
        present |= req.on[i] | req.on[half + i];
        permitted &= req.allowed[i] & req.allowed[half + i];
        diff |= (req.on[i] ^ req.on[half + i]) | (req.allowed[i] ^ req.allowed[half + i]);
      }
      if (present == 0 || permitted == ~Word{0}) {
        if (present) cover.push(req.prefix);
        for (unsigned i = 0; i < 2 * half; ++i)
          req.result[i] = present ? ~Word{0} : Word{0};
        break;
      }
      if (diff == 0) {
        frames[pending++] = {req, Next::repeat};
        --req.vars;
        continue;
      }
      frames[pending++] = {req, Next::low};
      for (unsigned i = 0; i < half; ++i)
        req.scratch[i] = req.on[i] & ~req.allowed[half + i];
      req = {req.scratch, req.allowed, req.result, req.scratch + 3 * half, req.vars - 1,
             req.prefix | (Cube{1} << (2 * (req.vars - 1)))};
    }
    if (req.vars <= 6) *req.result = isop_word(*req.on, *req.allowed, req.vars, req.prefix, cover);
    if (cover.overflow()) return;

    while (pending) {
      auto& frame = frames[pending - 1];
      const auto& parent = frame.req;
      const unsigned half = 1u << (parent.vars - 7);
      const Words child_on = parent.scratch;
      const Words child_allowed = child_on + half;
      const Words common = child_allowed + half;
      const Words child_scratch = common + half;
      switch (frame.returned) {
        case Next::low:
          for (unsigned i = 0; i < half; ++i) child_on[i] = parent.on[half + i] & ~parent.allowed[i];
          req = {child_on, parent.allowed + half, parent.result + half, child_scratch,
                 parent.vars - 1, parent.prefix | (Cube{2} << (2 * (parent.vars - 1)))};
          frame.returned = Next::high;
          break;
        case Next::high:
          for (unsigned i = 0; i < half; ++i) {
            child_on[i] = (parent.on[i] & ~parent.result[i]) |
                          (parent.on[half + i] & ~parent.result[half + i]);
            child_allowed[i] = parent.allowed[i] & parent.allowed[half + i];
          }
          req = {child_on, child_allowed, common, child_scratch, parent.vars - 1, parent.prefix};
          frame.returned = Next::common;
          break;
        case Next::common:
          for (unsigned i = 0; i < half; ++i) {
            parent.result[i] |= common[i];
            parent.result[half + i] |= common[i];
          }
          --pending;
          continue;
        case Next::repeat:
          for (unsigned i = 0; i < half; ++i) parent.result[half + i] = parent.result[i];
          --pending;
          continue;
      }
      break;
    }
    if (!pending) return;
  }
}

template <class ConstWords, class Scratch>
AIG_REFACTOR_HD inline void isop(ConstWords truth, unsigned vars, bool complement,
                                 Scratch& scratch) {
  if (vars <= 6) {
    const Word on = truth[0] ^ (complement ? ~Word{0} : Word{0});
    isop_word(on, on, vars, 0, scratch.cover);
    return;
  }
  if (complement) {
    const unsigned words = 1u << (vars - 6);
    for (unsigned i = 0; i < words; ++i) scratch.inverse[i] = ~truth[i];
    truth = scratch.inverse;
  }
  isop_words(truth, truth, scratch.result, vars, 0, scratch.cover, scratch.words);
}

template <class Cubes>
AIG_REFACTOR_HD inline void sort_cubes(Cubes cubes, unsigned size) {
  // A single large, reversed cover can stall the rest of its warp.
  // Use Knuth's gaps for long covers and insertion sort alone for short ones.
  unsigned gap = 1;
  while (3 * gap + 1 <= size / 2) gap = 3 * gap + 1;
  for (; gap; gap /= 3) {
    for (unsigned i = gap; i < size; ++i) {
      const Cube cube = cubes[i];
      unsigned j = i;
      while (j >= gap && cube < cubes[j - gap]) {
        cubes[j] = cubes[j - gap];
        j -= gap;
      }
      cubes[j] = cube;
    }
  }
}

template <class Builder, class Cubes = Cube*, class Joins = Join*>
class Factor {
 public:
  // The scratch holds kMaxCubes cubes and joins kMaxJoins entries.
  AIG_REFACTOR_HD Factor(Builder& builder, Cubes scratch, Joins joins)
      : builder_(builder), scratch_(scratch), joins_(joins) {}

  AIG_REFACTOR_HD Lit run(Cubes cubes, unsigned size) {
    // Each descent removes at least one signed literal from its subcover.
    // Keep these continuations in bounded scratch on the GPU.
    const Joins stack = joins_;
    unsigned pending = 0;
    unsigned first = 0;
    while (true) {
      Lit result;
      if (size <= 1) {
        result = size ? literals(cubes[first], false) : 0;
      } else {
        const auto split = partition(cubes + first, size);
        if (split.factor == kLitInvalid) return kLitInvalid;
        if (split.quotients) {
          stack[pending++] = {split.factor, first + split.quotients,
                              split.remainder, false};
          size = split.quotients;
          continue;
        }
        // Only the final sum needs numeric order to reproduce the same AND tree.
        sort_cubes(cubes + first, size);
        result = sum(cubes + first, size);
      }
      while (pending && result != kLitInvalid) {
        const auto join = stack[--pending];
        result = combine(join.left, result, join.disjunction);
        if (join.remainder && result != kLitInvalid) {
          stack[pending++] = {result, 0, 0, true};
          first = join.offset;
          size = join.remainder;
          break;
        }
      }
      // A top-level remainder stays pending until its final OR join.
      if (!pending || result == kLitInvalid) return result;
    }
  }

 private:
  struct Split {
    Lit factor;
    unsigned quotients;
    unsigned remainder;
  };

  AIG_REFACTOR_HD Split partition(Cubes cubes, unsigned size) {
    Cube common = cubes[0];
    for (unsigned i = 1; i < size; ++i) common &= cubes[i];
    if (common) {
      const Lit product = literals(common, false);
      for (unsigned i = 0; i < size; ++i) cubes[i] ^= common;
      return {product, size, 0};
    }

    const Cube repeated = most_frequent_literals(cubes, size);
    const Cube divisor = repeated & (Cube{0} - repeated);
    if (!divisor) return {0, 0, 0};

    // ISOP emits cubes lexicographically (highest variable first: low, high, absent).
    // Stable filtering and removing a fixed literal preserve that order, so equal
    // quotients still compare element by element without sorting the entire cover.
    Cube group = divisor;
    for (Cube rest = repeated & ~divisor; rest; rest &= rest - 1) {
      const Cube term = rest & (Cube{0} - rest);
      if (same_quotient(cubes, size, divisor, term)) group |= term;
    }
    const Lit factor = literals(group, true);
    if (factor == kLitInvalid) return {kLitInvalid, 0, 0};

    unsigned quotients = 0, remainder = 0;
    for (unsigned i = 0; i < size; ++i) {
      const Cube cube = cubes[i];
      if (cube & divisor) cubes[quotients++] = cube ^ divisor;
      if (!(cube & group)) scratch_[remainder++] = cube;
    }
    for (unsigned i = 0; i < remainder; ++i) cubes[quotients + i] = scratch_[i];
    return {factor, quotients, remainder};
  }

  AIG_REFACTOR_HD Lit combine(Lit a, Lit b, bool disjunction) {
    if (a == kLitInvalid || b == kLitInvalid) return kLitInvalid;
    const Lit inv = static_cast<Lit>(disjunction);
    const Lit result = builder_.and_lit(a ^ inv, b ^ inv);
    return result == kLitInvalid ? result : result ^ inv;
  }

  AIG_REFACTOR_HD Lit literals(Cube bits, bool disjunction) {
    if (!bits) return disjunction ? 0 : 1;
    Lit items[2 * kMaxLeaves];
    unsigned count = 0;
    for (Cube rest = bits; rest; rest &= rest - 1) {
      const unsigned i = first_bit(rest);
      const Lit leaf = builder_.leaf(i / 2, (i & 1u) == 0);
      if (leaf == kLitInvalid) return kLitInvalid;
      items[count++] = leaf;
    }
    if constexpr (requires(Lit lit) { builder_.level(lit); }) {
      // After a scan finds nothing, only pairs with the next merged item (slot 0) are new.
      bool rescan = true;
      while (count > 1) {
        unsigned left = count, right = count;
        if constexpr (requires(Lit lit, std::uint32_t& out) { builder_.existing_level(lit, lit, out); }) {
          if (count > 2) existing_pair(items, count, disjunction, rescan, left, right);
          rescan = left != count;
        }
        if (left == count) {
          // Combine the two earliest arrivals. This minimizes the final level
          // of a pure AND or OR tree without assuming equal leaf levels.
          for (unsigned slot = 0; slot < 2; ++slot) {
            unsigned best = slot;
            for (unsigned i = slot + 1; i < count; ++i) {
              if (builder_.level(items[i]) < builder_.level(items[best])) best = i;
            }
            const Lit item = items[slot];
            items[slot] = items[best];
            items[best] = item;
          }
          left = 0;
          right = 1;
        }
        items[left] = combine(items[left], items[right], disjunction);
        if (items[left] == kLitInvalid) return kLitInvalid;
        items[right] = items[--count];
      }
    } else {
      while (count > 1) {
        const unsigned pairs = count / 2;
        for (unsigned i = 0; i < pairs; ++i) {
          items[i] = combine(items[2 * i], items[2 * i + 1], disjunction);
          if (items[i] == kLitInvalid) return kLitInvalid;
        }
        if (count & 1u) items[pairs] = items[count - 1];
        count -= pairs;
      }
    }
    return items[0];
  }

  // A pair whose AND is already in the graph costs no node, so it goes first, earliest
  // level first.
  AIG_REFACTOR_HD void existing_pair(const Lit* items, unsigned count, bool disjunction,
                                     bool all, unsigned& left, unsigned& right) const {
    const Lit inv = static_cast<Lit>(disjunction);
    std::uint32_t best = 0;
    for (unsigned i = 0; i < (all ? count - 1 : 1u); ++i) {
      for (unsigned j = i + 1; j < count; ++j) {
        std::uint32_t level;
        if (!builder_.existing_level(items[i] ^ inv, items[j] ^ inv, level)) continue;
        if (left == count || level < best) {
          left = i;
          right = j;
          best = level;
        }
      }
    }
  }

  AIG_REFACTOR_HD Lit sum(Cubes cubes, unsigned size) {
    Lit partial[9];  // one slot per power of two through kMaxCubes (256)
    static_assert(kMaxCubes <= 1u << 8);
    for (unsigned i = 0; i < size; ++i) {
      Lit product = literals(cubes[i], false);
      unsigned slot = 0;
      for (unsigned carry = i; (carry & 1u) && product != kLitInvalid; carry >>= 1)
        product = combine(partial[slot++], product, true);
      if (product == kLitInvalid) return product;
      partial[slot] = product;
    }
    Lit result = 0;
    for (unsigned remaining = size, slot = 0; remaining && result != kLitInvalid;
         remaining >>= 1, ++slot) {
      if (remaining & 1u) result = combine(partial[slot], result, true);
    }
    return result;
  }

  AIG_REFACTOR_HD static Cube most_frequent_literals(Cubes cubes, unsigned size) {
    // Count all literal polarities in parallel. Plane j holds bit j
    // of the frequency of each signed literal, including count 256.
    constexpr unsigned width = 9;
    static_assert(kMaxCubes < (1u << width));
    Cube planes[width]{};
    for (unsigned i = 0; i < size; ++i) {
      Cube carry = cubes[i];
      for (auto& plane : planes) {
        const auto next = plane & carry;
        plane ^= carry;
        carry = next;
      }
    }

    // Discard counts below two, then keep only the maximum, MSB first.
    Cube repeated = 0;
    for (unsigned j = 1; j < width; ++j) repeated |= planes[j];
    for (unsigned j = width; j-- > 0;) {
      const auto higher = repeated & planes[j];
      if (higher) repeated = higher;
    }
    return repeated;
  }

  AIG_REFACTOR_HD static bool same_quotient(Cubes cubes, unsigned size, Cube a, Cube b) {
    unsigned i = 0, j = 0;
    while (true) {
      while (i < size && !(cubes[i] & a)) ++i;
      while (j < size && !(cubes[j] & b)) ++j;
      if (i == size || j == size) return i == j;
      if ((cubes[i++] ^ a) != (cubes[j++] ^ b)) return false;
    }
  }

  Builder& builder_;
  Cubes scratch_;
  Joins joins_;
};

// Each variable with complementary cofactors contributes one XOR. Their
// indicators are independent, so setting all of them to zero gives the
// residual function before we build the XOR tree.
template <class ConstWords>
AIG_REFACTOR_HD inline unsigned affine_support(ConstWords truth, unsigned vars) {
  const unsigned words = vars <= 6 ? 1 : 1u << (vars - 6);
  unsigned support = 0;
  for (unsigned var = 0; var < vars; ++var) {
    bool inverses = true;
    if (var < 6) {
      const Word mask = low_mask(var);
      const unsigned shift = 1u << var;
      for (unsigned i = 0; i < words && inverses; ++i) {
        inverses = ((truth[i] ^ (truth[i] >> shift)) & mask) == mask;
      }
    } else {
      const unsigned half = 1u << (var - 6);
      for (unsigned off = 0; off < words && inverses; off += 2 * half) {
        for (unsigned i = off; i < off + half && inverses; ++i) {
          inverses = (truth[i] ^ truth[i + half]) == ~Word{0};
        }
      }
    }
    if (inverses) support |= 1u << var;
  }
  return support;
}

template <class Builder>
AIG_REFACTOR_HD Lit xor_lit(Builder& builder, Lit a, Lit b) {
  if (a < 2 || b < 2) return a ^ b;
  const Lit phase = (a ^ b) & 1u;
  a ^= a & 1u;
  b ^= b & 1u;
  if (a == b) return phase;
  const Lit lo = builder.and_lit(a, b ^ 1u);
  if (lo == kLitInvalid) return kLitInvalid;
  const Lit hi = builder.and_lit(a ^ 1u, b);
  if (hi == kLitInvalid) return kLitInvalid;
  const Lit result = builder.and_lit(lo ^ 1u, hi ^ 1u);
  return result == kLitInvalid ? result : result ^ (phase ^ 1u);
}

template <class Builder>
AIG_REFACTOR_HD Lit combine_affine(Builder& builder, Lit base, unsigned support) {
  if (!support || base == kLitInvalid) return base;
  Lit items[kMaxLeaves + 1];
  unsigned count = 1;
  items[0] = base;
  for (unsigned bits = support; bits; bits &= bits - 1) {
    const Lit leaf = builder.leaf(first_bit(bits), false);
    if (leaf == kLitInvalid) return kLitInvalid;
    items[count++] = leaf;
  }
  while (count > 1) {
    if constexpr (requires(Lit lit) { builder.level(lit); }) {
      for (unsigned slot = 0; slot < 2; ++slot) {
        unsigned best = slot;
        for (unsigned i = slot + 1; i < count; ++i)
          if (builder.level(items[i]) < builder.level(items[best])) best = i;
        const Lit temp = items[slot];
        items[slot] = items[best];
        items[best] = temp;
      }
    }
    items[0] = xor_lit(builder, items[0], items[1]);
    if (items[0] == kLitInvalid) return kLitInvalid;
    items[1] = items[--count];
  }
  return items[0];
}
}  // namespace sop

// Strip affine variables once, then factor both polarities of the reduced table.
template <class ConstWords, class Words>
AIG_REFACTOR_HD inline ConstWords affine_base(ConstWords truth, unsigned leaves, unsigned affine,
                                              Words base) {
  if (!affine) return truth;
  const unsigned words = leaves <= 6 ? 1 : 1u << (leaves - 6);
  for (unsigned i = 0; i < words; ++i) {
    auto word = truth[i & ~(affine >> 6)];
    for (unsigned vars = affine & 63u; vars; vars &= vars - 1) {
      const auto var = sop::first_bit(vars);
      word &= sop::low_mask(var);
      word |= word << (1u << var);
    }
    base[i] = word;
  }
  return base;
}

template <class Builder, class Scratch>
using FactorFor = sop::Factor<Builder, std::decay_t<decltype(Scratch::cubes)>,
                              std::decay_t<decltype(Scratch::joins)>>;

template <class ConstWords, class Builder, class Scratch>
AIG_REFACTOR_HD Lit factor_truth(ConstWords truth, unsigned leaves, unsigned affine,
                               bool complement, Builder& builder, Scratch& scratch) {
  auto& cover = scratch.cover;
  cover.size = 0;
  sop::isop(truth, leaves, complement, scratch);
  if (cover.overflow()) return kLitInvalid;
  const Lit lit = FactorFor<Builder, Scratch>(builder, scratch.cubes, scratch.joins).run(cover.cubes, cover.size);
  if (lit == kLitInvalid) return kLitInvalid;
  return sop::combine_affine(builder, lit ^ static_cast<Lit>(complement), affine);
}

// Factor any function f with on <= f <= allowed: the rows outside the care set are free.
template <class ConstWords, class Builder, class Scratch>
AIG_REFACTOR_HD Lit factor_interval(ConstWords on, ConstWords allowed, unsigned leaves,
                                    Builder& builder, Scratch& scratch) {
  auto& cover = scratch.cover;
  cover.size = 0;
  if (leaves <= 6) sop::isop_word(on[0], allowed[0], leaves, 0, cover);
  else sop::isop_words(on, allowed, scratch.result, leaves, 0, cover, scratch.words);
  if (cover.overflow()) return kLitInvalid;
  return FactorFor<Builder, Scratch>(builder, scratch.cubes, scratch.joins).run(cover.cubes, cover.size);
}

}  // namespace aig::refactor_detail

#undef AIG_REFACTOR_HD
