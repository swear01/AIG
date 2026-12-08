// Included beside the bottom-up cut helpers. A top-down search starts with
// the root literal and substitutes the fanins of one boundary node at a time.

__device__ bool expand_leaf(AigView g, const LocalCut& parent, unsigned slot, LocalCut& cut) {
  const auto size = size_of(parent.meta);
  const NodeId node = parent.leaves[slot];
  const Lit a = g.fanin0[node], b = g.fanin1[node];
  const NodeId left = a >> 1, right = b >> 1;
  NodeId merged[kMaxCutLeaves + 1];
  unsigned n = 0;
  for (unsigned i = 0; i < size; ++i) {
    if (i != slot) merged[n++] = parent.leaves[i];
  }
  const NodeId additions[] = {left, right};
  for (NodeId leaf : additions) {
    if (leaf == 0) continue;
    unsigned i = 0;
    while (i < n && merged[i] < leaf) ++i;
    if (i < n && merged[i] == leaf) continue;
    if (n == kMaxCutLeaves) return false;
    for (unsigned j = n++; j > i; --j) merged[j] = merged[j - 1];
    merged[i] = leaf;
  }

  // Move the expanded input to the last variable before taking its cofactors.
  unsigned table = truth_of(parent.meta);
  for (unsigned i = slot; i + 1 < size; ++i) table = swap_adjacent(table, i);
  const auto mask = variable_mask(size - 1);
  const auto shift = 1u << (size - 1);
  const auto lo = (table & mask) | ((table & mask) << shift);
  const auto hi = (table & ~mask) | ((table & ~mask) >> shift);
  unsigned positions = 0, x = 0, y = 0, p = 0;
  for (unsigned i = 0; i < n; ++i) {
    const auto leaf = merged[i];
    cut.leaves[i] = leaf;
    if (leaf == left) x = i;
    if (leaf == right) y = i;
    if (p == slot) ++p;
    if (p < size && parent.leaves[p] == leaf) {
      positions |= 1u << i;
      ++p;
    }
  }
  const auto leaf_truth = [](Lit lit, unsigned position) {
    const unsigned positive = lit >> 1 ? 0xffffu ^ variable_mask(position) : 0;
    return positive ^ (lit & 1u ? 0xffffu : 0u);
  };
  const unsigned pick = leaf_truth(a, x) & leaf_truth(b, y);
  cut.meta = pack(n, 0, (stretch(lo, positions) & ~pick) |
                         (stretch(hi, positions) & pick));
  return true;
}

__device__ LocalCut minimize(LocalCut cut, const std::uint32_t* fanout) {
  unsigned truth = truth_of(cut.meta), support = 0, value = 0, ones = 0;
  const auto size = size_of(cut.meta);
  unsigned kept = 0;
  for (unsigned i = 0; i < size; ++i) {
    const auto mask = variable_mask(i);
    if ((truth & mask) != ((truth >> (1u << i)) & mask)) kept |= 1u << i;
  }
  for (unsigned i = 0; i < size; ++i) {
    if ((kept & (1u << i)) == 0) continue;
    for (unsigned j = i; j > support; --j) truth = swap_adjacent(truth, j - 1);
    const auto f = fanout[cut.leaves[i]];
    value += min(f, 1000u);
    ones += f == 1;
    cut.leaves[support++] = cut.leaves[i];
  }
  for (unsigned i = support; i < kMaxCutLeaves; ++i) cut.leaves[i] = 0;
  cut.meta = pack(support, support < 2 ? 1001 : ones == 4 ? 1 : min(value, 1000u), truth);
  return cut;
}

__device__ bool same_cut(const LocalCut& a, const LocalCut& b) {
  if (a.meta != b.meta) return false;
  for (unsigned i = 0; i < size_of(a.meta); ++i) {
    if (a.leaves[i] != b.leaves[i]) return false;
  }
  return true;
}

// Fills result with the cuts of one root and returns how many.
__device__ unsigned search_top_down(AigView g, const std::uint32_t* fanout, NodeId node,
                                    LocalCut* result) {
  constexpr unsigned kSearchBudget = 32;
  LocalCut queue[kSearchBudget];
  unsigned queued = 1, kept = 0;
  queue[0] = trivial(node);
  for (unsigned i = 0; i < queued; ++i) {
    const auto parent = queue[i];
    if (i > 0) {
      const auto cut = minimize(parent, fanout);
      if (!size_of(cut.meta)) {
        result[0] = cut;
        return 1;
      }
      save_cut(result, kept, cut);
    }
    for (unsigned j = size_of(parent.meta); j && queued < kSearchBudget; --j) {
      if (parent.leaves[j - 1] < g.first_and) continue;
      LocalCut next{};
      if (!expand_leaf(g, parent, j - 1, next)) continue;
      unsigned k = 1;
      while (k < queued && !same_cut(next, queue[k])) ++k;
      if (k == queued) queue[queued++] = next;
    }
  }
  return kept;
}

template <unsigned Period>
__global__ void enumerate_top_down(AigView g, const std::uint32_t* fanout, CutArrays cuts,
                                   const std::uint32_t* level, const std::uint8_t* required) {
  const auto node = g.first_and + detail::thread_index();
  if (node >= g.node_count || (required && !required[node])) return;
  if constexpr (Period > 1) {
    if (level[node] % Period != 0) return;
  }
  LocalCut result[kMaxCutsPerNode - 1];
  const auto kept = search_top_down(g, fanout, node, result);
  for (unsigned i = 0; i < kept; ++i) cuts.store(node, i + 1, result[i]);
  cuts.count[node] = kept + 1;
}

// The same search for a list of roots. Cuts are stored by list position, packed.
__global__ void enumerate_top_down_listed(AigView g, const std::uint32_t* fanout, CutArrays cuts,
                                          const NodeId* roots) {
  const auto i = detail::thread_index();
  if (i >= cuts.n) return;
  LocalCut result[kMaxCutsPerNode - 1];
  const auto kept = search_top_down(g, fanout, roots[i], result);
  for (unsigned k = 0; k < kept; ++k) cuts.store<true>(i, k + 1, result[k]);
  cuts.count[i] = kept + 1;
}
