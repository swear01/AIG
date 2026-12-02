#include "rewrite/commit.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <string>
#include <utility>

#include "analysis/analysis.hpp"

namespace aig {

namespace {

using Clock = std::chrono::steady_clock;

std::uint64_t ns_since(Clock::time_point t) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count());
}

Error invalid(std::string msg) { return Error{ErrorCode::kInvalidGraph, std::move(msg)}; }

// Use both the original and rebuilt timing to identify roots that can be
// restored to shorten an overflowing path. The rebuilt batch is checked again.
void prune_delaying_winners(const Aig& g, const Aig& rewritten, const Canonicalizer& canon,
                            std::span<const Candidate> cands, SnapshotLevels snapshot,
                            std::uint32_t max_depth, std::vector<std::uint32_t>& kept) {
  Analysis timing;
  analyze(rewritten, timing);
  const auto mapped = canon.old_to_new();
  const auto limit = std::uint64_t{max_depth} + 1;
  const auto mapped_level = [&](NodeId id) {
    return mapped[id] == kLitInvalid ? snapshot.forward[id] : timing.level[lit_id(mapped[id])];
  };
  std::erase_if(kept, [&](std::uint32_t i) {
    const auto root = cands[i].root;
    const auto lit = mapped[root];
    if (lit == kLitInvalid) return false;
    const auto out = lit_id(lit);
    const auto level = timing.level[out];
    if (level + std::uint64_t{timing.rev_level[out]} <= limit ||
        level + std::uint64_t{snapshot.reverse[root]} <= limit) return false;
    const auto restored = 1 + std::max(mapped_level(lit_id(g.fanin0[root])),
                                       mapped_level(lit_id(g.fanin1[root])));
    return level > restored;
  });
}

std::vector<std::uint32_t> budget_winners(const Aig& g, std::span<const Candidate> cands,
                                          std::span<const std::uint32_t> winners,
                                          SnapshotLevels snapshot, std::uint32_t max_depth) {
  constexpr auto unset = std::numeric_limits<std::uint32_t>::max();
  const auto n = g.num_nodes();
  std::vector<std::uint32_t> win_of(n, unset);
  std::size_t max_local = 0;
  for (std::uint32_t i : winners) {
    win_of[cands[i].root] = i;
    max_local = std::max(max_local, cands[i].rep.ands.size());
  }
  std::vector<std::uint32_t> required(n);
  for (NodeId id = 0; id < n; ++id) {
    const auto cap = static_cast<std::int64_t>(max_depth) + 1 - snapshot.reverse[id];
    required[id] = static_cast<std::uint32_t>(std::max<std::int64_t>(snapshot.forward[id], cap));
  }

  std::vector<std::uint32_t> loc;
  loc.reserve(max_local);
  const auto constrain = [](std::uint32_t& slot, std::uint32_t cap) {
    slot = std::min(slot, cap);
  };
  for (NodeId id = n; id-- > g.first_and();) {
    const auto limit = required[id];
    // A dependency cycle can restore the original edges of a winner.
    const auto fanin_limit = limit == 0 ? 0 : limit - 1;
    constrain(required[lit_id(g.fanin0[id])], fanin_limit);
    constrain(required[lit_id(g.fanin1[id])], fanin_limit);
    if (win_of[id] == unset) continue;
    const auto& rep = cands[win_of[id]].rep;
    loc.resize(rep.ands.size());
    const auto level_of = [&](RepRef r) {
      if (r.is_local()) return loc[r.index()];
      // Lower IDs have yet to choose: test against their snapshot levels now,
      // then propagate required levels before considering their replacements.
      // Higher IDs have already made their choices within their assigned limits.
      return r.index() < id ? snapshot.forward[r.index()] : required[r.index()];
    };
    for (std::size_t k = 0; k < loc.size(); ++k)
      loc[k] = 1 + std::max(level_of(rep.ands[k][0]), level_of(rep.ands[k][1]));
    if (level_of(rep.outputs[0]) > limit) {
      win_of[id] = unset;
      continue;
    }

    loc.assign(loc.size(), unset);
    const auto require = [&](RepRef r, std::uint32_t cap) {
      constrain(r.is_local() ? loc[r.index()] : required[r.index()], cap);
    };
    require(rep.outputs[0], limit);
    for (std::size_t k = loc.size(); k-- > 0;) {
      if (loc[k] == unset) continue;
      const auto cap = loc[k] == 0 ? 0 : loc[k] - 1;
      require(rep.ands[k][0], cap);
      require(rep.ands[k][1], cap);
    }
  }

  std::vector<std::uint32_t> kept;
  kept.reserve(winners.size());
  for (std::uint32_t i : winners) {
    if (win_of[cands[i].root] == i) kept.push_back(i);
  }
  return kept;
}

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
    if (static_cast<std::int64_t>(g.num_ands()) - static_cast<std::int64_t>(r->num_ands()) < gain) {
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
  Analysis snapshot;
  if (too_deep && (old_levels.size() < g.num_nodes() || rev_levels.size() < g.num_nodes())) {
    analyze(g, snapshot);
    old_levels = snapshot.level;
    rev_levels = snapshot.rev_level;
  }
  const auto retry = [&](std::span<const std::uint32_t> kept) {
    ++local.depth_retries;
    local.depth_dropped = static_cast<std::uint32_t>(winners.size() - kept.size());
    result = run(kept);
    too_deep = result && depth(*result) > max_depth;
  };
  if (too_deep) {
    const SnapshotLevels levels{old_levels, rev_levels};
    std::vector<std::uint32_t> pruned(winners.begin(), winners.end());
    prune_delaying_winners(g, *result, canon, cands, levels, max_depth, pruned);
    const auto budgeted = budget_winners(g, cands, winners, levels, max_depth);
    const auto score = [&](std::span<const std::uint32_t> kept) {
      std::int64_t gain = 0;
      for (auto i : kept) gain += cands[i].gain;
      return std::pair{gain, kept.size()};
    };
    const auto* preferred = &budgeted;
    const auto* alternate = &pruned;
    if (pruned.size() < winners.size() &&
        (budgeted.size() == winners.size() || score(pruned) > score(budgeted))) {
      std::swap(preferred, alternate);
    }
    if (preferred->size() < winners.size()) retry(*preferred);
    if (too_deep && alternate->size() < winners.size() && *alternate != *preferred) {
      retry(*alternate);
    }
  }
  if (too_deep) {
    std::vector<std::uint32_t> kept;
    for (std::uint32_t i : winners) {
      if (cands[i].new_level <= old_levels[cands[i].root]) kept.push_back(i);
    }
    local.depth_fallback = true;
    retry(kept);
    local.depth_fallback_dropped = local.depth_dropped;
    if (too_deep) {
      result = std::unexpected(invalid("depth exceeds the bound after the non-deepening commit"));
    }
  }
  return finish(std::move(result));
}

}  // namespace aig
