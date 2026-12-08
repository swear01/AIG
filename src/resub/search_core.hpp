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
inline constexpr std::uint32_t kLargeGraphAnds = 65'536;

struct GraphView {
  const Lit* fanin0;
  const Lit* fanin1;
  const std::uint32_t* fanout;
  const std::uint32_t* level;
  const std::uint32_t* rev_level;
  const std::uint32_t* fanout_begin;
  const NodeId* fanout_nodes;
  NodeId first_and;
  NodeId node_count;

  AIG_RESUB_HD bool large() const { return node_count - first_and >= kLargeGraphAnds; }
  AIG_RESUB_HD std::uint32_t fanout_limit() const { return large() ? 32u : 256u; }
};

struct RootCandidate {
  std::int32_t gain;
  std::uint32_t new_level;
  Lit output;
  Lit ands[2][2];
  std::uint8_t n_local, n_own, n_prot;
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
    mutable std::uint8_t remaining_[kMaxWindowNodes + 1];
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

   private:
    mutable std::uint64_t truth_[kMaxWindowNodes + 1][Words];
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

  AIG_RESUB_HD explicit Window(Store store) : Store::WindowArrays(store) { remaining(0) = 0; }

  AIG_RESUB_HD std::uint32_t probe(NodeId n) const {
    auto s = (n * 0x9e3779b9u) >> 24;
    while (slot(s) != 0 && id(slot(s)) != n) s = (s + 1) & (kSlots - 1);
    return s;
  }
  AIG_RESUB_HD std::uint8_t find(NodeId n) const { return n == 0 ? 0 : slot(probe(n)); }
  AIG_RESUB_HD std::uint8_t add(NodeId n) {
    const auto s = probe(n);
    if (slot(s) == 0) {
      id(++nodes) = n;
      remaining(nodes) = kManyRefs;
      slot(s) = static_cast<std::uint8_t>(nodes);
    }
    return slot(s);
  }

  AIG_RESUB_HD void build(GraphView g, NodeId root, std::uint32_t max_leaves) {
    leaf(nl++) = add(root);
    while (ni < kMaxWindowAnds) {
      std::uint32_t chosen = nl, cost = 3;
      for (std::uint32_t i = 0; i < nl; ++i) {
        const auto n = id(leaf(i));
        if (n < g.first_and) continue;
        const auto a = lit_id(g.fanin0[n]), b = lit_id(g.fanin1[n]);
        const auto next = std::uint32_t{a != 0 && find(a) == 0} +
                          std::uint32_t{b != 0 && b != a && find(b) == 0};
        if (nl - 1 + next > max_leaves) continue;
        if (next < cost ||
            (next == cost && g.level[n] > g.level[id(leaf(chosen))])) {
          chosen = i;
          cost = next;
        }
      }
      if (chosen == nl) break;
      const auto index = leaf(chosen);
      const auto n = id(index);
      for (auto i = chosen + 1; i < nl; ++i) leaf(i - 1) = leaf(i);
      --nl;
      for (std::uint32_t i = 0; i < 2; ++i) {
        const auto lit = i == 0 ? g.fanin0[n] : g.fanin1[n];
        auto fi = find(lit_id(lit));
        if (fi == 0 && lit_id(lit) != 0) {
          fi = add(lit_id(lit));
          leaf(nl++) = fi;
        }
        fanin(index, i) = static_cast<std::uint8_t>((fi << 1) | (lit & 1u));
      }
      remaining(index) =
          static_cast<std::uint8_t>(g.fanout[n] < kManyRefs ? g.fanout[n] : kManyRefs);
      // Expansion is driven by reconvergence. Simulation needs topology.
      auto i = ni++;
      while (i != 0 && id(inside(i - 1)) > n) {
        inside(i) = inside(i - 1);
        --i;
      }
      inside(i) = index;
    }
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
    static_assert(Lanes == 4 || Lanes == 16);
    constexpr auto mask = (1u << Lanes) - 1;
    const auto first_lane = (threadIdx.x % 32) & ~(Lanes - 1);
    return __all_sync(mask << first_lane, condition);
  }
#endif
  return condition;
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

  AIG_RESUB_HD std::uint32_t find_unates(GraphView g, const Window<Store>& w,
                                        const Table& required_rows, std::uint32_t max_level,
                                        std::uint32_t exclude, List out) const {
    std::uint32_t n = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
      const std::uint32_t index = divisor(i);
      if (index == exclude || g.level[w.id(index)] > max_level) continue;
      const auto table = truth(index);
      if (table.contains(required_rows)) out[n++] = static_cast<std::uint16_t>(index << 1);
      else if (table.contains(required_rows, true)) {
        out[n++] = static_cast<std::uint16_t>((index << 1) | 1u);
      }
    }
    return n;
  }

  AIG_RESUB_HD void collect_cone(GraphView g, const Window<Store>& w, std::uint32_t required) {
    set_truth(0, {});
    for (std::uint32_t i = 0; i < w.nl; ++i) {
      const auto index = w.leaf(i);
      set_truth(index, Table::variable(i));
      if (g.level[w.id(index)] <= required) divisor(count++) = index;
    }
    for (std::uint32_t i = 0; i < w.ni; ++i) {
      const auto index = w.inside(i);
      const auto n = w.id(index);
      const auto a = w.fanin(index, 0), b = w.fanin(index, 1);
      set_truth(index, phased(a >> 1, a & 1u) & phased(b >> 1, b & 1u));
      if (w.remaining(index) != 0 && g.level[n] <= required) divisor(count++) = index;
    }
  }

  AIG_RESUB_HD void collect_sides(GraphView g, Window<Store>& w, std::uint32_t required) {
    if (g.fanout_begin == nullptr) return;
    const auto capacity = g.large() ? 64u : kMaxDivisors;
    const auto fanout_limit = g.fanout_limit();
    for (std::uint32_t i = 0; i < count && count < capacity; ++i) {
      const std::uint32_t index = divisor(i);
      const auto n = w.id(index);
      const auto begin = g.fanout_begin[n], end = g.fanout_begin[n + 1];
      if (end - begin > fanout_limit) continue;
      for (auto j = begin; j < end && count < capacity; ++j) {
        const auto next = g.fanout_nodes[j];
        const auto a = g.fanin0[next], b = g.fanin1[next];
        const bool left = lit_id(a) == n;
        const auto side = left ? b : a;
        const auto sibling = w.find(lit_id(side));
        // Node zero is a known constant. Other inputs need a truth table
        // and must stay outside the MFFC (including the root).
        if (lit_id(side) != 0 && (sibling == 0 || w.remaining(sibling) == 0)) continue;
        if (g.level[next] > required || w.find(next) != 0) continue;
        const auto added = w.add(next);
        set_truth(added, phased(index, lit_is_complement(left ? a : b)) &
                             phased(sibling, lit_is_complement(side)));
        divisor(count++) = added;
      }
    }
  }

};

struct Trial {
  Lit output;
  Lit ands[2][2];
  std::uint8_t n_local = 0;
  std::uint32_t level;

  AIG_RESUB_HD static bool matches(GraphView g, NodeId n, Lit a, Lit b) {
    const auto x = g.fanin0[n], y = g.fanin1[n];
    return (a == x && b == y) || (a == y && b == x);
  }

  template <class Store>
  AIG_RESUB_HD Lit gate(GraphView g, const Window<Store>& w, Lit a, Lit b) {
    const auto a_id = lit_id(a), b_id = lit_id(b);
    if (a_id < g.node_count && b_id < g.node_count && g.fanout_begin != nullptr) {
      const auto small = g.fanout[a_id] <= g.fanout[b_id] ? a_id : b_id;
      const auto begin = g.fanout_begin[small], end = g.fanout_begin[small + 1];
      if (end - begin <= g.fanout_limit()) {
        for (auto i = begin; i < end; ++i) {
          const auto n = g.fanout_nodes[i];
          if (!matches(g, n, a, b)) continue;
          const auto index = w.find(n);
          if (index != 0 && w.remaining(index) != 0) return make_lit(n);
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
  if (found && (gain < best.gain || (gain == best.gain && trial.level >= best.new_level))) return;
  found = true;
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
                           const Truth<Words, Lanes, Sampled>& target, bool complement,
                           typename Divisors<Store, Words, Lanes, Sampled>::List outer,
                           std::uint32_t count, bool& found, RootCandidate& best) {
  const auto opposite = ~target;
  const Truth<Words, Lanes, Sampled> zero{};
  for (std::uint32_t k = 0; k < count; ++k) {
    const auto ci = outer[k] >> 1;
    const auto c = make_lit(w.id(ci), outer[k] & 1u);
    const auto missing = divs.phased(ci, outer[k] & 1u) & opposite;
    // On C's true rows, A & B must match the target for AND-AND or its
    // inverse for AND-OR. Both factors must cover every required true row.
    for (std::uint32_t phase = 0; phase < 2; ++phase) {
      const bool invert = phase != 0;
      const auto& keep = invert ? missing : target;
      const auto& clear = invert ? target : missing;
      const auto factors = divs.factors();
      std::uint32_t n = 0;
      if (invert) {
        n = divs.find_unates(g, w, keep, required - 2, ci, factors);
      } else {
        // In AND-AND, keep is the target for every outer divisor. These
        // same unates were already found at the outer gate's depth bound.
        for (std::uint32_t i = 0; i < count; ++i) {
          const auto index = outer[i] >> 1;
          if (index != ci && g.level[w.id(index)] <= required - 2) factors[n++] = outer[i];
        }
      }
      for (std::uint32_t i = 0; i < n; ++i) {
        const auto ai = factors[i] >> 1;
        const auto al = make_lit(w.id(ai), factors[i] & 1u);
        const auto a = divs.phased(ai, factors[i] & 1u) & clear;
        for (std::uint32_t j = i + 1; j < n; ++j) {
          const auto bi = factors[j] >> 1;
          if (!a.matches_and(divs.truth(bi), factors[j] & 1u, zero)) continue;
          const auto bl = make_lit(w.id(bi), factors[j] & 1u);
          Trial trial;
          const auto inner = lit_not_cond(trial.gate(g, w, al, bl), invert);
          if (Trial::matches(g, root, inner, c)) continue;
          trial.output = lit_not_cond(trial.gate(g, w, inner, c), complement);
          const auto inner_level = 1 + max_level(g.level[lit_id(al)], g.level[lit_id(bl)]);
          trial.level = 1 + max_level(inner_level, g.level[lit_id(c)]);
          consider(trial, required, min_gain, found, best);
          if constexpr (Sampled) {
            if (found) return;
          }
        }
      }
    }
  }
}

template <class Store, std::uint32_t Words, std::uint32_t Lanes, bool Sampled = false>
AIG_RESUB_HD bool match(Store store, GraphView g, NodeId root, Window<Store>& w,
                       std::uint32_t required, std::int32_t min_gain, std::uint32_t max_new,
                       RootCandidate& best) {
  Divisors<Store, Words, Lanes, Sampled> divs(store);
  divs.collect_cone(g, w, required);
  const auto target = divs.truth(w.find(root));
  const Truth<Words, Lanes, Sampled> zero{};
  bool found = false;
  const bool is_zero = target == zero;
  if (is_zero || target == ~zero) {
    Trial trial;
    trial.output = is_zero ? kLitFalse : kLitTrue;
    trial.level = 0;
    consider(trial, required, min_gain, found, best);
    return found;
  }
  divs.collect_sides(g, w, required);
  const auto opposite = ~target;
  for (std::uint32_t i = 0; i < divs.count; ++i) {
    const std::uint32_t idx = divs.divisor(i);
    const auto table = divs.truth(idx);
    const bool inv = table == opposite;
    if (!inv && !(table == target)) continue;
    Trial trial;
    trial.output = make_lit(w.id(idx), inv);
    trial.level = g.level[w.id(idx)];
    consider(trial, required, min_gain, found, best);
    if constexpr (Sampled) {
      if (found) return true;
    }
  }
  if (found || max_new == 0 || best.n_own < min_gain + 1) return found;

  if (required == 0) return false;
  std::uint32_t counts[2];
  for (std::uint32_t phase = 0; phase < 2; ++phase) {
    const auto t = phase == 0 ? target : opposite;
    const auto unate = divs.unates(phase);
    const auto count = counts[phase] = divs.find_unates(g, w, t, required - 1, 0, unate);
    for (std::uint32_t i = 0; i < count; ++i) {
      const auto a = make_lit(w.id(unate[i] >> 1), unate[i] & 1u);
      const auto at = divs.phased(unate[i] >> 1, unate[i] & 1u);
      for (std::uint32_t j = i + 1; j < count; ++j) {
        if (!at.matches_and(divs.truth(unate[j] >> 1), unate[j] & 1u, t)) continue;
        const auto b = make_lit(w.id(unate[j] >> 1), unate[j] & 1u);
        if (Trial::matches(g, root, a, b)) continue;
        Trial trial;
        trial.output = lit_not_cond(trial.gate(g, w, a, b), phase != 0);
        trial.level = 1 + max_level(g.level[lit_id(a)], g.level[lit_id(b)]);
        consider(trial, required, min_gain, found, best);
        if constexpr (Sampled) {
          if (found) return true;
        }
      }
    }
  }
  if (found || max_new < 2 || best.n_own < min_gain + 2 || required < 2) return found;
  for (std::uint32_t phase = 0; phase < 2; ++phase) {
    const auto& t = phase == 0 ? target : opposite;
    match_two(g, root, w, required, min_gain, divs, t, phase != 0, divs.unates(phase),
              counts[phase], found, best);
    if constexpr (Sampled) {
      if (found) return true;
    }
  }
  return found;
}

template <unsigned MaxLeaves = kMaxLeaves, unsigned Lanes = 1, bool Screen = false,
          class Store = FrameStore>
AIG_RESUB_HD inline bool search_root(GraphView g, NodeId root, std::uint32_t max_depth,
                                    const ResubSearchOptions& options, RootCandidate& out,
                                    bool* needs_exact = nullptr, Store store = {}) {
  if (g.fanout[root] == 0 || g.node_count >= (1u << 30)) return false;
  const std::uint64_t bound = static_cast<std::uint64_t>(max_depth) + 1;
  if (g.rev_level[root] > bound) return false;
  auto required = static_cast<std::uint32_t>(bound - g.rev_level[root]);
  if (options.preserve_levels && required > g.level[root]) required = g.level[root];

  Window<Store> w(store);
  w.build(g, root, options.max_leaves);
  out.n_own = static_cast<std::uint8_t>(w.mffc());
  const std::int32_t min_gain = options.zero_gain ? 0 : 1;
  if constexpr (Screen) {
    if (w.nl > 8) {
      // Restricting truth tables to common rows can only add possible matches.
      // Return the root for a full check without publishing the sampled candidate.
      *needs_exact =
          match<Store, 4, 1, true>(store, g, root, w, required, min_gain, options.max_new_nodes, out);
      return false;
    }
  }
  auto found = false;
  if (w.nl <= 6) {
    found = match<Store, 1, Lanes>(store, g, root, w, required, min_gain, options.max_new_nodes, out);
  } else if (w.nl <= 8) {
    constexpr auto words_per_lane = Lanes <= 4 ? 4 / Lanes : 1;
    found = match<Store, words_per_lane, Lanes>(store, g, root, w, required, min_gain,
                                                options.max_new_nodes, out);
  } else if constexpr (MaxLeaves > 8 && !Screen) {
    if (w.nl <= 10)
      found = match<Store, 16 / Lanes, Lanes>(store, g, root, w, required, min_gain,
                                              options.max_new_nodes, out);
    else if constexpr (MaxLeaves > 10)
      found = match<Store, 64 / Lanes, Lanes>(store, g, root, w, required, min_gain,
                                              options.max_new_nodes, out);
  }
  if (!found || lane<Lanes>() != 0) return false;

  for (std::uint32_t i = 0, count = 0; i < w.ni; ++i) {
    const auto index = w.inside(i);
    if (w.remaining(index) == 0) out.own[count++] = w.id(index);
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
