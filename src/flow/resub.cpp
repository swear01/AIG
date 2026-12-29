// Run the shared root search on the host. Commit one replacement at a
// time: care sets from overlapping windows cannot be used simultaneously.
#include <numeric>

#include "aig/canon.hpp"
#include "analysis/analysis.hpp"
#include "internal.hpp"
#include "parallel.hpp"
#include "resub/search_core.hpp"

namespace aig::run {
namespace {
struct IndexedGraph {
  const Aig& g;
  Analysis analysis;
  std::vector<std::uint32_t> offsets, next;
  std::vector<resub_detail::FanoutEdge> edges;

  explicit IndexedGraph(const Aig& graph) : g(graph) {}
  void refresh() {
    offsets.assign(g.num_nodes() + 1, 0);
    analyze(g, analysis);
    for (NodeId v = g.first_and(); v < g.num_nodes(); ++v) {
      ++offsets[lit_id(g.fanin0[v]) + 1];
      ++offsets[lit_id(g.fanin1[v]) + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    edges.resize(offsets.back());
    next = offsets;
    for (NodeId v = g.first_and(); v < g.num_nodes(); ++v) {
      const Lit a = g.fanin0[v], b = g.fanin1[v];
      edges[next[lit_id(a)]++] = resub_detail::FanoutEdge::make(v, a, b);
      edges[next[lit_id(b)]++] = resub_detail::FanoutEdge::make(v, b, a);
    }
  }

  resub_detail::GraphView view() const {
    return {g.fanin0.data(),
            g.fanin1.data(),
            analysis.fanout.data(),
            analysis.level.data(),
            analysis.rev_level.data(),
            offsets.data(),
            edges.data(),
            g.first_and(),
            g.num_nodes()};
  }
};

// Commit only the first hit in the serial scan. A negative result can
// become positive after a rewrite, so never reuse even misses across commits.
NodeId propose(const IndexedGraph& index, NodeId cursor, unsigned bound,
               ResubSearchOptions opts, cpu::Team& team) {
  const auto first = index.g.first_and();
  const auto count = cursor - first;
  std::atomic<unsigned> next{0}, best{count};
  team.run([&] {
    auto view = index.view();
    for (;;) {
      const auto begin = next.fetch_add(parallel::chunk, std::memory_order_relaxed);
      if (begin >= best.load(std::memory_order_relaxed)) break;
      const auto end = begin + parallel::chunk;
      for (auto i = begin; i < end && i < best.load(std::memory_order_relaxed); ++i) {
        resub_detail::RootCandidate candidate{};
        if (!resub_detail::search_root(view, cursor - 1 - i, bound, opts, candidate)) continue;
        auto old = best.load();
        while (old > i && !best.compare_exchange_weak(old, i)) {}
        break;
      }
    }
  });
  return cursor - best.load();
}

bool worthwhile(const IndexedGraph& index, ResubSearchOptions opts) {
  const auto& a = index.analysis;
  const auto n = index.g.num_ands();
  if (n < parallel::chain_min) return false;
  const bool chain = n <= uint64_t(a.depth) * parallel::chain_width;
  const unsigned threshold = chain ? parallel::chain_min : parallel::resub_min;
  if (n < threshold) return false;
  // Wider truth tables and two-node trials dominate the cost of eligible
  // roots. First-level ANDs have only primary inputs in their cuts.
  uint64_t eligible = 0;
  for (auto k = index.g.first_and(); k < index.g.num_nodes(); ++k)
    eligible += a.fanout[k] && a.level[k] > 1;
  return eligible * opts.max_leaves * (1 + opts.max_new_nodes) >= 36ULL * threshold;
}
}  // namespace

Aig resub(Aig g, unsigned bound, ResubSearchOptions opts, cpu::Team* team, unsigned* used) {
  if (used) *used = 1;
  if (!bound) bound = depth(g);
  // Decrease the cursor even on zero gain. Reindex after a commit, not
  // after every miss. No stale fanout, level or truth data survive a change.
  auto cursor = g.num_nodes();
  IndexedGraph index(g);
  Canonicalizer canon;
  bool parallel_scan = false, initial = true, dense = true;
  while (cursor > g.first_and()) {
    index.refresh();
    if (initial) {
      parallel_scan = team && team->size() > 1 && worthwhile(index, opts);
      initial = false;
    }
    // Frequent commits invalidate speculation almost immediately. In a
    // dense region wait for a run of misses before waking the helpers.
    const auto start = cursor;
    const auto batch = parallel::chunk * (team ? team->size() : 1);
    const auto prefix = dense ? batch : 0;
    while (cursor > g.first_and()) {
      if (parallel_scan && start - cursor == prefix && cursor - g.first_and() >= batch) {
        if (used) *used = team->size();
        cursor = propose(index, cursor, bound, opts, *team);
        if (cursor == g.first_and()) break;
      }
      // Reopen the cut and check function, gain and level on the live graph.
      auto root = --cursor;
      resub_detail::RootCandidate c{};
      if (!resub_detail::search_root(index.view(), root, bound, opts, c)) continue;
      auto ref = [&](Lit x) {
        return lit_id(x) < g.num_nodes()
                   ? RepRef::old_lit(x)
                   : RepRef::local(lit_id(x) - g.num_nodes(), lit_is_complement(x));
      };
      Replacement r;
      r.roots.push_back(root);
      for (unsigned i = 0; i < c.n_local; i++)
        r.ands.push_back({ref(c.ands[i][0]), ref(c.ands[i][1])});
      r.outputs.push_back(ref(c.output));
      auto next = canon.run(g, {&r, 1});
      if (!next) throw std::runtime_error(next.error().message);
      if (depth(*next) <= bound && next->num_ands() <= g.num_ands()) {
        dense = start - cursor < batch;
        g = std::move(*next);
        cursor = std::min(cursor, g.num_nodes());
        break;
      }
    }
  }
  return g;
}
}  // namespace aig::run
