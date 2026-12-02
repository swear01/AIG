#include "analysis/analysis.hpp"

#include <algorithm>
#include <cassert>

namespace aig {

void analyze(const Aig& g, Analysis& out) {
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

  // rev_level[x] first holds the largest reverse level over x's fanouts
  // (0 for a PO reference). All fanouts of x have larger IDs, so going down
  // by ID a node is final when reached.
  for (NodeId id = n; id-- > 0;) {
    const std::uint32_t r = ++out.rev_level[id];
    if (g.is_and(id)) {
      std::uint32_t& r0 = out.rev_level[lit_id(g.fanin0[id])];
      std::uint32_t& r1 = out.rev_level[lit_id(g.fanin1[id])];
      r0 = std::max(r0, r);
      r1 = std::max(r1, r);
    }
  }
}

namespace {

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
constexpr std::uint32_t stretch(std::uint32_t t, int nvars, unsigned phase) {
  int var = nvars - 1;
  for (int i = 3; i >= 0; --i) {
    if ((phase >> i) & 1u) {
      for (int k = var; k < i; ++k) t = swap_adjacent(t, k);
      --var;
    }
  }
  return t;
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
    for (std::uint32_t i = 0; i < kMaxCutsPerNode; ++i)
      if (!((used >> i) & 1u)) return static_cast<int>(i);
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
    for (std::uint32_t i = 0; i < kMaxCutsPerNode; ++i) {
      if (static_cast<int>(i) == id || !((used >> i) & 1u)) continue;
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
      // Merge the two sorted leaf lists; give up beyond 4 leaves.
      Cut m;
      int p = 0, q = 0, n = 0;
      bool ok = true;
      while (p < x.size || q < y.size) {
        NodeId v;
        if (q == y.size || (p < x.size && x.leaves[p] < y.leaves[q])) {
          v = x.leaves[p++];
        } else if (p == x.size || y.leaves[q] < x.leaves[p]) {
          v = y.leaves[q++];
        } else {
          v = x.leaves[p++];
          ++q;
        }
        if (n == 4) {
          ok = false;
          break;
        }
        m.leaves[n++] = v;
      }
      if (!ok) continue;
      m.size = static_cast<std::uint8_t>(n);

      const int slot = set.find_slot();
      WorkCut& w = set.s[slot];
      w.cut = m;
      w.sign = sign_of(m);
      set.used |= std::uint64_t{1} << slot;
      if (set.filter(slot)) continue;

      unsigned ph0 = 0, ph1 = 0;
      for (int k = 0; k < n; ++k) {
        for (int u = 0; u < x.size; ++u)
          if (x.leaves[u] == m.leaves[k]) ph0 |= 1u << k;
        for (int u = 0; u < y.size; ++u)
          if (y.leaves[u] == m.leaves[k]) ph1 |= 1u << k;
      }
      const std::uint32_t t0 = stretch(x.truth ^ inv0, x.size, ph0);
      const std::uint32_t t1 = stretch(y.truth ^ inv1, y.size, ph1);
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
  for (std::uint32_t i = 0; i < kMaxCutsPerNode; ++i) {
    if ((set.used >> i) & 1u) cuts[std::size_t{id} * kStride + cnt++] = set.s[i].cut;
  }
  counts[id] = cnt;
}

}  // namespace

void enumerate_cuts(const Aig& g, const Analysis& a, CutSet& out) {
  const std::uint32_t n = g.num_nodes();
  assert(a.fanout.size() == n && a.level.size() == n);
  // Fixed 8-slot stride while building, compacted in place afterwards.
  std::vector<std::uint8_t> counts(n, 0);
  out.cuts.assign(std::size_t{n} * kStride, Cut{});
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
  // IDs are topological, so increasing ID order respects every dependency.
  // Nodes of equal level only read lower IDs and write their own slots.
  for (NodeId id = g.first_and(); id < n; ++id) build_node(g, a, id, cuts, counts.data());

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

}  // namespace aig
