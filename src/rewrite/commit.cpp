#include "rewrite/commit.hpp"

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>

namespace aig {

namespace {

using Clock = std::chrono::steady_clock;

std::uint64_t ns_since(Clock::time_point t) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count());
}

Error invalid(std::string msg) { return Error{ErrorCode::kInvalidGraph, std::move(msg)}; }

}  // namespace

Result<Aig> commit(Canonicalizer& canon, const Aig& g, std::span<const Candidate> cands,
                   std::span<const std::uint32_t> winners,
                   std::span<const std::uint32_t> old_levels, std::uint32_t max_depth,
                   CommitStats* stats, std::span<const std::uint32_t> rev_levels,
                   const ReadSnapshotLevels& read_levels) {
  const auto t0 = Clock::now();
  CommitStats local;
  const auto finish = [&](Result<Aig> result) {
    local.total_ns = ns_since(t0);
    if (stats) *stats = local;
    return result;
  };

  std::vector<std::reference_wrapper<const Replacement>> reps;
  auto run = [&](std::span<const std::uint32_t> ids) -> Result<Aig> {
    reps.clear();
    reps.reserve(ids.size());
    std::int64_t gain = 0;
    for (std::uint32_t i : ids) {
      reps.emplace_back(cands[i].rep);
      gain += cands[i].gain;
    }
    const auto t = Clock::now();
    auto r = canon.run_selected(g, reps);
    local.canon_ns += ns_since(t);
    if (!r) return r;
    // A winner with a root dropped for a dependency cycle realises no gain;
    // count each candidate once even if several of its roots were dropped.
    local.dropped = canon.dropped();
    std::uint32_t dropped_cands = 0;
    if (local.dropped != 0) {
      const auto& dr = canon.dropped_roots();
      for (std::uint32_t i : ids) {
        bool hit = false;
        for (NodeId r : cands[i].rep.roots) {
          hit = hit || std::find(dr.begin(), dr.end(), r) != dr.end();
        }
        if (hit) {
          gain -= cands[i].gain;
          ++dropped_cands;
        }
      }
    }
#ifndef NDEBUG
    if (
        static_cast<std::int64_t>(g.num_ands()) - static_cast<std::int64_t>(r->num_ands()) < gain) {
      return std::unexpected(invalid("commit removed fewer ANDs than the summed gain"));
    }
#endif
    local.gain_sum = gain;
    local.committed = static_cast<std::uint32_t>(ids.size()) - dropped_cands;
    return r;
  };

  auto result = run(winners);
  bool too_deep = result && depth(*result) > max_depth;
  if (too_deep && read_levels) {
    auto levels = read_levels();
    if (!levels) return finish(std::unexpected(levels.error()));
    if (levels->forward.size() < g.num_nodes() || levels->reverse.size() < g.num_nodes()) {
      return finish(std::unexpected(invalid("snapshot levels are shorter than the graph")));
    }
    old_levels = levels->forward;
    rev_levels = levels->reverse;
  }
  if (too_deep && rev_levels.size() >= g.num_nodes()) {
    // Drop only the winners whose actual new level (leaves and reused nodes
    // at their levels after the earlier winners) exceeds the root's required
    // level, then rebuild. Costs one linear pass; the blanket fallback below
    // stays as the guarantee.
    const std::uint32_t n = g.num_nodes();
    std::vector<std::int32_t> win_of(n, -1);
    for (std::uint32_t i : winners) win_of[cands[i].root] = static_cast<std::int32_t>(i);
    std::vector<std::uint32_t> lv(old_levels.begin(), old_levels.end());
    std::vector<std::uint32_t> loc;
    std::vector<std::uint32_t> kept;
    for (NodeId id = g.first_and(); id < n; ++id) {
      const std::uint32_t natural =
          1 + std::max(lv[lit_id(g.fanin0[id])], lv[lit_id(g.fanin1[id])]);
      lv[id] = natural;
      if (win_of[id] < 0) continue;
      const Candidate& c = cands[static_cast<std::uint32_t>(win_of[id])];
      loc.assign(c.rep.ands.size(), 0);
      auto level_of = [&](RepRef r) { return r.is_local() ? loc[r.index()] : lv[r.index()]; };
      for (std::size_t k = 0; k < c.rep.ands.size(); ++k)
        loc[k] = 1 + std::max(level_of(c.rep.ands[k][0]), level_of(c.rep.ands[k][1]));
      const std::uint32_t out = level_of(c.rep.outputs[0]);
      if (static_cast<std::int64_t>(out) + rev_levels[id] <=
          static_cast<std::int64_t>(max_depth) + 1) {
        lv[id] = out;
        kept.push_back(static_cast<std::uint32_t>(win_of[id]));
      }
    }
    local.depth_fallback = true;
    result = run(kept);
    too_deep = result && depth(*result) > max_depth;
  }
  if (too_deep) {
    std::vector<std::uint32_t> kept;
    for (std::uint32_t i : winners) {
      if (cands[i].new_level <= old_levels[cands[i].root]) kept.push_back(i);
    }
    local.depth_fallback = true;
    result = run(kept);
    if (result && depth(*result) > max_depth) {
      result = std::unexpected(invalid("depth exceeds the bound after the non-deepening commit"));
    }
  }
  return finish(std::move(result));
}

}  // namespace aig
