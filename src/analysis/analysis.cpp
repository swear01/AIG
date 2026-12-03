#include "analysis/analysis.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <numeric>

#include "analysis/cpu_executor.hpp"

namespace aig {

namespace {

constexpr std::uint32_t kCutGrain = 64;
constexpr std::uint32_t kReverseGrain = 2048;

void analyze_forward(const Aig& g, Analysis& out) {
  const std::uint32_t n = g.num_nodes();
  out.fanout.assign(n, 0);
  out.level.assign(n, 0);
  out.rev_level.assign(n, 0);

  for (NodeId id = g.first_and(); id < n; ++id) {
    const NodeId a = lit_id(g.fanin0[id]);
    const NodeId b = lit_id(g.fanin1[id]);
    ++out.fanout[a];
    ++out.fanout[b];
    out.level[id] = 1 + std::max(out.level[a], out.level[b]);
  }
  out.depth = 0;
  for (Lit po : g.pos) {
    ++out.fanout[lit_id(po)];
    out.depth = std::max(out.depth, out.level[lit_id(po)]);
  }
}

void raise_reverse_serial(std::uint32_t& dst, std::uint32_t value) {
  dst = std::max(dst, value);
}

template <class Raise>
void visit_reverse(const Aig& g, std::uint32_t* reverse, NodeId id, Raise raise) {
  // All fanouts have already published their reverse levels.
  const std::uint32_t r = ++reverse[id];
  raise(reverse[lit_id(g.fanin0[id])], r);
  raise(reverse[lit_id(g.fanin1[id])], r);
}

void analyze_reverse(const Aig& g, Analysis& out) {
  auto* reverse = out.rev_level.data();
  for (NodeId id = g.num_nodes(); id-- > g.first_and();)
    visit_reverse(g, reverse, id, raise_reverse_serial);
  for (NodeId id = 0; id < g.first_and(); ++id) ++reverse[id];
}

std::uint32_t build_layers(const Aig& g, const Analysis& a, CpuLayers& layers) {
  const NodeId first = g.first_and();
  const NodeId n = g.num_nodes();
  const std::uint32_t max_level = *std::max_element(a.level.begin() + first, a.level.end());
  layers.begin.assign(std::size_t{max_level} + 1, 0);
  for (NodeId id = first; id < n; ++id) ++layers.begin[a.level[id]];
  std::uint32_t max_width = 0, parallel_nodes = 0;
  for (const auto width : layers.begin) {
    max_width = std::max(max_width, width);
    if (width > kCutGrain) parallel_nodes += width;
  }
  // Keep ID-order locality when most nodes would still run serially.
  if (max_width < 2 * kCutGrain || parallel_nodes < g.num_ands() / 2) {
    layers.begin.clear();
    return 0;
  }
  std::partial_sum(layers.begin.begin(), layers.begin.end(), layers.begin.begin());
  layers.nodes.resize(g.num_ands());
  for (NodeId id = n; id-- > first;) layers.nodes[--layers.begin[a.level[id]]] = id;
  layers.begin.push_back(g.num_ands());
  return max_width;
}

void raise_reverse(std::uint32_t& dst, std::uint32_t value) {
  static_assert(std::atomic_ref<std::uint32_t>::required_alignment <= alignof(std::uint32_t));
  const std::atomic_ref ref(dst);
  auto prev = ref.load(std::memory_order_relaxed);
  while (prev < value && !ref.compare_exchange_weak(prev, value, std::memory_order_relaxed)) {}
}

void analyze_reverse_layers(const Aig& g, Analysis& out, CpuExecutor& executor,
                            const CpuLayers& layers) {
  auto* reverse = out.rev_level.data();
  for (std::size_t level = layers.begin.size() - 1; --level > 0;) {
    const auto begin = layers.begin[level], end = layers.begin[level + 1];
    if (end - begin < 2 * kReverseGrain) {
      for (auto i = begin; i < end; ++i)
        visit_reverse(g, reverse, layers.nodes[i], raise_reverse_serial);
    } else {
      executor.for_each(begin, end, kReverseGrain, [&](std::uint32_t i) {
        // Publishers in this layer can share a fanin, which is always below it.
        visit_reverse(g, reverse, layers.nodes[i], raise_reverse);
      });
    }
  }
  for (NodeId id = 0; id < g.first_and(); ++id) ++reverse[id];
}

constexpr std::uint16_t kMask[4][2] = {
    {0x5555, 0xAAAA}, {0x3333, 0xCCCC}, {0x0F0F, 0xF0F0}, {0x00FF, 0xFF00}};

// Swaps adjacent variables iVar and iVar+1 of a 4-variable truth table.
constexpr std::uint32_t swap_adjacent(std::uint32_t t, int i) {
  switch (i) {
    case 0:
      return (t & 0x9999) | ((t & 0x2222) << 1) | ((t & 0x4444) >> 1);
    case 1:
      return (t & 0xC3C3) | ((t & 0x0C0C) << 2) | ((t & 0x3030) >> 2);
    default:
      return (t & 0xF00F) | ((t & 0x00F0) << 4) | ((t & 0x0F00) >> 4);
  }
}

// Re-expresses a truth table over `nvars` variables on the merged cut:
// bit i of `phase` says merged position i is one of the table's variables
// (in order). Same as ABC Kit_TruthStretch.
constexpr std::uint32_t stretch_bits(std::uint32_t t, int nvars, unsigned phase) {
  int var = nvars - 1;
  for (int i = 3; i >= 0; --i) {
    if ((phase >> i) & 1u) {
      for (int k = var; k < i; ++k) t = swap_adjacent(t, k);
      --var;
    }
  }
  return t;
}

constexpr auto kStretched = [] {
  std::array<std::array<std::uint16_t, 256>, 15> tables{};
  for (unsigned phase = 0; phase < tables.size(); ++phase) {
    const int nvars = std::popcount(phase);
    const unsigned period = 1u << nvars;
    for (unsigned truth = 0; truth < tables[phase].size(); ++truth) {
      std::uint32_t repeated = 0;
      for (unsigned i = 0; i < 16; i += period)
        repeated |= (truth & ((1u << period) - 1)) << i;
      tables[phase][truth] = static_cast<std::uint16_t>(stretch_bits(repeated, nvars, phase));
    }
  }
  return tables;
}();

constexpr std::uint32_t stretch(std::uint32_t t, unsigned phase) {
  return phase == 15 ? t : kStretched[phase][t & 255u];
}

// Inverse of stretch: removes the variables not in `phase`.
constexpr std::uint32_t shrink(std::uint32_t t, unsigned phase) {
  int var = 0;
  for (int i = 0; i < 4; ++i) {
    if ((phase >> i) & 1u) {
      for (int k = i - 1; k >= var; --k) t = swap_adjacent(t, k);
      ++var;
    }
  }
  return t;
}

// Working cut: leaves plus a hashed signature for fast subset tests.
struct WorkCut {
  Cut cut;
  std::uint32_t sign = 0;
};

constexpr std::uint32_t sign_of(const Cut& c) {
  std::uint32_t s = 0;
  for (int i = 0; i < c.size; ++i) s |= 1u << (c.leaves[i] & 31u);
  return s;
}

// a's leaves are a subset of b's (both sorted).
constexpr bool is_subset(const Cut& a, const Cut& b) {
  int j = 0;
  for (int i = 0; i < a.size; ++i) {
    while (j < b.size && b.leaves[j] < a.leaves[i]) ++j;
    if (j == b.size || b.leaves[j] != a.leaves[i]) return false;
  }
  return true;
}

std::uint16_t cut_value(const Cut& c, const std::vector<std::uint32_t>& fanout) {
  std::uint32_t value = 0, ones = 0;
  for (int i = 0; i < c.size; ++i) {
    const std::uint32_t f = fanout[c.leaves[i]];
    value += f;
    ones += (f == 1);
  }
  if (c.size < 2) return 1001;
  if (value > 1000) value = 1000;
  if (ones > 3) value = 5 - ones;
  return static_cast<std::uint16_t>(value);
}

// The 8 slots of one node while it is being built.
struct SlotSet {
  std::array<WorkCut, kMaxCutsPerNode> s;
  std::uint64_t used = 0;  // slot bit mask; one bit per slot, so <= 64 slots

  // CULS-fast FindCut: first free slot, else evict the lowest value among
  // cuts with > 2 leaves, then == 2, then < 2 (first slot wins ties).
  int find_slot() {
    constexpr std::uint64_t all = ~std::uint64_t{0} >> (64 - kMaxCutsPerNode);
    if (const auto free = ~used & all) return std::countr_zero(free);
    for (int pass = 0; pass < 3; ++pass) {
      int ans = -1;
      for (std::uint32_t i = 0; i < kMaxCutsPerNode; ++i) {
        const int sz = s[i].cut.size;
        const bool match = pass == 0 ? sz > 2 : pass == 1 ? sz == 2 : sz < 2;
        if (match && (ans < 0 || s[i].cut.value < s[ans].cut.value))
          ans = static_cast<int>(i);
      }
      if (ans >= 0) {
        used &= ~(std::uint64_t{1} << ans);
        return ans;
      }
    }
    assert(false);
    return 0;  // unreachable: 8 slots, at most 2 of them with < 2 leaves
  }

  // CULS-fast CutFilter: drops stored cuts that slot `id` makes redundant;
  // returns true (and frees `id`) if `id` itself is redundant.
  bool filter(int id) {
    const WorkCut& me = s[id];
    for (auto remaining = used & ~(std::uint64_t{1} << id); remaining;
         remaining &= remaining - 1) {
      const auto i = std::countr_zero(remaining);
      if (i == 0) {  // trivial cut stays even when a size-0 cut dominates it
        if (s[0].cut.size == 1 && me.cut.size == 0) continue;
      }
      const WorkCut& o = s[i];
      if (o.cut.size > me.cut.size) {
        if ((o.sign & me.sign) != me.sign) continue;
        if (is_subset(me.cut, o.cut)) used &= ~(std::uint64_t{1} << i);
      } else {
        if ((o.sign & me.sign) != o.sign) continue;
        if (is_subset(o.cut, me.cut)) {
          used &= ~(std::uint64_t{1} << id);
          return true;
        }
      }
    }
    return false;
  }
};

constexpr std::uint32_t kStride = kMaxCutsPerNode;

// Builds the cut set of AND node `id` into out_cuts[id*8 ..] (count in
// counts[id]). Reads only the (already final) cuts of its two fanins and
// writes only its own slots, so nodes of one level are independent.
void build_node(const Aig& g, const Analysis& a, NodeId id, Cut* cuts,
                std::uint8_t* counts) {
  const Lit l0 = g.fanin0[id], l1 = g.fanin1[id];
  const NodeId n0 = lit_id(l0), n1 = lit_id(l1);
  const Cut* c0 = cuts + std::size_t{n0} * kStride;
  const Cut* c1 = cuts + std::size_t{n1} * kStride;
  const int k0 = counts[n0], k1 = counts[n1];

  SlotSet set;
  {
    Cut t;
    t.leaves[0] = id;
    t.size = 1;
    t.truth = 0xAAAA;
    t.value = cut_value(t, a.fanout);
    set.s[0] = {t, sign_of(t)};
    set.used = 1;
  }
  const std::uint32_t inv0 = lit_is_complement(l0) ? 0xFFFFu : 0u;
  const std::uint32_t inv1 = lit_is_complement(l1) ? 0xFFFFu : 0u;

  for (int i = 0; i < k0; ++i) {
    for (int j = 0; j < k1; ++j) {
      const Cut& x = c0[i];
      const Cut& y = c1[j];
      // Record each input's position in the merged cut while merging its leaves.
      Cut m;
      unsigned ph0 = 0, ph1 = 0;
      int p = 0, q = 0, n = 0;
      if (x.size == 4 || y.size == 4) {
        const bool lhs_full = x.size == 4;
        const Cut& largest = lhs_full ? x : y;
        const Cut& other = lhs_full ? y : x;
        unsigned matched = 0;
        if (other.size == 4) {
          if (largest.leaves != other.leaves) continue;
          matched = 15;
        } else {
          for (int k = 0; k < 4 && q < other.size; ++k) {
            if (largest.leaves[k] == other.leaves[q]) {
              ++q;
              matched |= 1u << k;
            }
          }
          if (q != other.size) continue;
        }
        m.leaves = largest.leaves;
        ph0 = lhs_full ? 15 : matched;
        ph1 = lhs_full ? matched : 15;
        n = 4;
      } else {
        while (n < 4 && (p < x.size || q < y.size)) {
          const unsigned bit = 1u << n;
          if (q == y.size || (p < x.size && x.leaves[p] < y.leaves[q])) {
            m.leaves[n++] = x.leaves[p++];
            ph0 |= bit;
          } else if (p == x.size || y.leaves[q] < x.leaves[p]) {
            m.leaves[n++] = y.leaves[q++];
            ph1 |= bit;
          } else {
            m.leaves[n++] = x.leaves[p++];
            ++q;
            ph0 |= bit;
            ph1 |= bit;
          }
        }
        if (p != x.size || q != y.size) continue;
      }
      m.size = static_cast<std::uint8_t>(n);

      const int slot = set.find_slot();
      WorkCut& w = set.s[slot];
      w.cut = m;
      w.sign = sign_of(m);
      set.used |= std::uint64_t{1} << slot;
      if (set.filter(slot)) continue;

      const std::uint32_t t0 = stretch(x.truth ^ inv0, ph0);
      const std::uint32_t t1 = stretch(y.truth ^ inv1, ph1);
      std::uint32_t truth = t0 & t1 & 0xFFFFu;

      // Support minimisation: drop leaves the function does not depend on.
      unsigned keep = 0;
      int kept = 0;
      for (int k = 0; k < n; ++k) {
        if ((truth & kMask[k][0]) != ((truth & kMask[k][1]) >> (1 << k))) {
          keep |= 1u << k;
          ++kept;
        }
      }
      Cut r = m;
      if (kept != n) {
        truth = shrink(truth, keep) & 0xFFFFu;
        int o = 0;
        for (int k = 0; k < n; ++k)
          if ((keep >> k) & 1u) r.leaves[o++] = m.leaves[k];
        for (; o < 4; ++o) r.leaves[o] = 0;
        r.size = static_cast<std::uint8_t>(kept);
        w.cut = r;
        w.sign = sign_of(r);
        w.cut.truth = static_cast<std::uint16_t>(truth);
        set.filter(slot);
      }
      // Slot may have been freed by the second filter; the value is still
      // computed as in CULS, but a freed slot stays free.
      w.cut.truth = static_cast<std::uint16_t>(truth);
      w.cut.size = r.size;
      w.cut.value = cut_value(w.cut, a.fanout);
      if (r.size < 2) goto done;
    }
  }
done:
  std::uint8_t cnt = 0;
  for (auto remaining = set.used; remaining; remaining &= remaining - 1)
    cuts[std::size_t{id} * kStride + cnt++] = set.s[std::countr_zero(remaining)].cut;
  counts[id] = cnt;
}

void enumerate_cuts_impl(const Aig& g, const Analysis& a, CutSet& out,
                         CpuExecutor* executor, const CpuLayers* layers,
                         std::span<const std::uint8_t> required) {
  const std::uint32_t n = g.num_nodes();
  assert(a.fanout.size() == n && a.level.size() == n);
  assert(required.empty() || required.size() == n);
  // Fixed 8-slot stride while building, compacted in place afterwards.
  std::vector<std::uint8_t> counts(n, 0);
  out.cuts.resize(std::size_t{n} * kStride);
  Cut* cuts = out.cuts.data();

  cuts[0] = Cut{};  // constant: one cut with no leaves, truth 0
  cuts[0].value = 1001;
  counts[0] = 1;
  for (NodeId id = 1; id <= g.num_pis; ++id) {
    Cut t;
    t.leaves[0] = id;
    t.size = 1;
    t.truth = 0xAAAA;
    t.value = cut_value(t, a.fanout);
    cuts[std::size_t{id} * kStride] = t;
    counts[id] = 1;
  }
  const auto build = [&](NodeId id) {
    if (required.empty() || required[id]) build_node(g, a, id, cuts, counts.data());
  };
  if (layers && !layers->begin.empty()) {
    assert(executor && layers->nodes.size() == g.num_ands());
    for (std::size_t level = 1; level + 1 < layers->begin.size(); ++level) {
      executor->for_each(layers->begin[level], layers->begin[level + 1], kCutGrain,
                         [&](std::uint32_t i) {
                           build(layers->nodes[i]);
                         });
    }
  } else {
    for (NodeId id = g.first_and(); id < n; ++id) build(id);
  }

  out.begin.assign(n + 1, 0);
  std::uint32_t pos = 0;
  for (NodeId id = 0; id < n; ++id) {
    out.begin[id] = pos;
    const Cut* src = cuts + std::size_t{id} * kStride;
    for (std::uint32_t k = 0; k < counts[id]; ++k) cuts[pos++] = src[k];
  }
  out.begin[n] = pos;
  out.cuts.resize(pos);
}

}  // namespace

void analyze(const Aig& g, Analysis& out) {
  analyze_forward(g, out);
  analyze_reverse(g, out);
}

void analyze(const Aig& g, Analysis& out, CpuExecutor& executor, CpuLayers& layers) {
  analyze_forward(g, out);
  layers.begin.clear();
  const bool group = executor.threads() > 1 && g.num_ands() >= 2 * kCutGrain;
  if (group && build_layers(g, out, layers) >= 2 * kReverseGrain)
    analyze_reverse_layers(g, out, executor, layers);
  else
    analyze_reverse(g, out);
}

void enumerate_cuts(const Aig& g, const Analysis& a, CutSet& out) {
  enumerate_cuts_impl(g, a, out, nullptr, nullptr, {});
}

void enumerate_cuts(const Aig& g, const Analysis& a, CutSet& out,
                    CpuExecutor& executor, const CpuLayers& layers,
                    std::span<const std::uint8_t> required) {
  enumerate_cuts_impl(g, a, out, &executor, &layers, required);
}

}  // namespace aig
