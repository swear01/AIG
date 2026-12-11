// Included beside the bottom-up cut helpers. A top-down search starts with
// the root literal and substitutes the fanins of one boundary node at a time.

// Replaces leaf `slot` of parent by its fanins a and b.
__device__ bool expand_leaf(const LocalCut& parent, unsigned slot, Lit a, Lit b, LocalCut& cut) {
  const auto size = size_of(parent.meta);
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

__device__ bool expand_leaf(AigView g, const LocalCut& parent, unsigned slot, LocalCut& cut) {
  const NodeId node = parent.leaves[slot];
  return expand_leaf(parent, slot, g.fanin0[node], g.fanin1[node], cut);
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

__device__ LocalCut shfl_cut(const LocalCut& cut, unsigned from) {
  constexpr unsigned kAll = 0xffffffffu;
  LocalCut out;
#pragma unroll
  for (unsigned k = 0; k < kMaxCutLeaves; ++k) out.leaves[k] = __shfl_sync(kAll, cut.leaves[k], from);
  out.meta = __shfl_sync(kAll, cut.meta, from);
  return out;
}

// The same search with one warp per root, for a list of roots that is too short to fill the
// GPU with one thread each. Lane k holds queue entry k, so the duplicate test of a new cut
// is one compare per lane, and the leaves of a parent expand on separate lanes. The queue
// grows in the order of search_top_down, so the kept cuts are the same.
__device__ void search_listed_root(AigView g, const std::uint32_t* fanout, CutArrays cuts,
                                   NodeId node, std::uint32_t i) {
  constexpr unsigned kAll = 0xffffffffu;
  constexpr unsigned kSearchBudget = 32;
  const unsigned lane = threadIdx.x & 31u;
  LocalCut mine = lane == 0 ? trivial(node) : LocalCut{};
  // The owner of an entry loads the fanins of its leaves as soon as it is queued, so the
  // loads overlap the work on earlier parents.
  Lit fanins[2 * kMaxCutLeaves];
  const auto load_fanins = [&] {
#pragma unroll
    for (unsigned k = 0; k < kMaxCutLeaves; ++k) {
      const NodeId leaf = mine.leaves[k];
      const bool and_leaf = k < size_of(mine.meta) && leaf >= g.first_and;
      fanins[2 * k] = and_leaf ? g.fanin0[leaf] : 0;
      fanins[2 * k + 1] = and_leaf ? g.fanin1[leaf] : 0;
    }
  };
  load_fanins();
  unsigned queued = 1;
  for (unsigned parent_index = 0; parent_index < queued && queued < kSearchBudget;
       ++parent_index) {
    const auto parent = shfl_cut(mine, parent_index);
    const unsigned size = size_of(parent.meta);
    // Lane l expands the leaf the serial search visits l-th, from the last one down.
    const unsigned slot = lane < size ? size - 1 - lane : 0;
    Lit a = 0, b = 0;
#pragma unroll
    for (unsigned k = 0; k < kMaxCutLeaves; ++k) {
      const Lit x = __shfl_sync(kAll, fanins[2 * k], parent_index);
      const Lit y = __shfl_sync(kAll, fanins[2 * k + 1], parent_index);
      if (k == slot) {
        a = x;
        b = y;
      }
    }
    LocalCut child{};
    const bool ok = lane < size && parent.leaves[slot] >= g.first_and &&
                    expand_leaf(parent, slot, a, b, child);
    const unsigned expanded = __ballot_sync(kAll, ok);
    for (unsigned c = 0; c < size && queued < kSearchBudget; ++c) {
      if (!((expanded >> c) & 1u)) continue;
      const auto next = shfl_cut(child, c);
      const bool dup = lane >= 1 && lane < queued && same_cut(next, mine);
      if (__ballot_sync(kAll, dup)) continue;
      if (lane == queued) {
        mine = next;
        load_fanins();
      }
      ++queued;
    }
  }
  LocalCut minimized{};
  const bool listed = lane >= 1 && lane < queued;
  if (listed) minimized = minimize(mine, fanout);
  const unsigned constant = __ballot_sync(kAll, listed && size_of(minimized.meta) == 0);
  if (constant) {
    const unsigned first = __ffs(static_cast<int>(constant)) - 1;
    if (lane == first) {
      cuts.store<true>(i, 1, minimized);
      cuts.count[i] = 2;
    }
    return;
  }
  LocalCut result[kMaxCutsPerNode - 1];
  unsigned kept = 0;
  for (unsigned k = 1; k < queued; ++k) {
    const auto cut = shfl_cut(minimized, k);
    if (lane == 0) save_cut(result, kept, cut);
  }
  if (lane != 0) return;
  for (unsigned k = 0; k < kept; ++k) cuts.store<true>(i, k + 1, result[k]);
  cuts.count[i] = kept + 1;
}

// A warp searches each root while the launch has a warp for every root; with more roots
// each thread searches its own, so a long list keeps every lane busy. Both give the same
// cuts. With `listed` the root count is the one the device holds, at most cuts.n. Without
// `roots`, root i is node base + i.
__global__ void enumerate_top_down_listed(AigView g, const std::uint32_t* fanout, CutArrays cuts,
                                          const NodeId* roots,
                                          const std::uint32_t* listed = nullptr,
                                          NodeId base = 0) {
  constexpr unsigned kWarps = detail::kBlockSize / 32;
  const auto count = listed ? min(*listed, cuts.n) : cuts.n;
  if (count <= gridDim.x * kWarps) {
    const auto i = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (i < count) search_listed_root(g, fanout, cuts, roots ? roots[i] : base + i, i);
    return;
  }
  for (auto i = detail::thread_index(); i < count; i += gridDim.x * blockDim.x) {
    LocalCut result[kMaxCutsPerNode - 1];
    const auto kept = search_top_down(g, fanout, roots ? roots[i] : base + i, result);
    for (unsigned k = 0; k < kept; ++k) cuts.store<true>(i, k + 1, result[k]);
    cuts.count[i] = kept + 1;
  }
}

