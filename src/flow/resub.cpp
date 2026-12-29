// Run the shared root search on the host. Commit one replacement at a
// time: care sets from overlapping windows cannot be used simultaneously.
#include <numeric>

#include "aig/canon.hpp"
#include "analysis/analysis.hpp"
#include "internal.hpp"
#include "resub/search_core.hpp"

namespace aig::run {
namespace {
struct IndexedGraph {
  const Aig& g;
  Analysis analysis;
  std::vector<std::uint32_t> offsets;
  std::vector<resub_detail::FanoutEdge> edges;

  explicit IndexedGraph(const Aig& graph) : g(graph), offsets(g.num_nodes() + 1) {
    analyze(g, analysis);
    for (NodeId v = g.first_and(); v < g.num_nodes(); ++v) {
      ++offsets[lit_id(g.fanin0[v]) + 1];
      ++offsets[lit_id(g.fanin1[v]) + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    edges.resize(offsets.back());
    auto next = offsets;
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
}  // namespace

Aig resub(Aig g, unsigned bound, ResubSearchOptions opts) {
  if (!bound) bound = depth(g);
  // Decrease the cursor even on zero gain. Reindex after a commit, not
  // after every miss. No stale fanout, level or truth data survive a change.
  auto cursor = g.num_nodes();
  while (cursor > g.first_and()) {
    IndexedGraph index(g);
    while (cursor > g.first_and()) {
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
      auto next = canonicalize(g, {&r, 1});
      if (!next) throw std::runtime_error(next.error().message);
      if (depth(*next) <= bound && next->num_ands() <= g.num_ands()) {
        g = std::move(*next);
        cursor = std::min(cursor, g.num_nodes());
        break;
      }
    }
  }
  return g;
}
}  // namespace aig::run
