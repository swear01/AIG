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
                   CommitStats* stats) {
  const auto t0 = Clock::now();
  CommitStats local;

  auto run = [&](std::span<const std::uint32_t> ids) -> Result<Aig> {
    std::vector<Replacement> reps;
    reps.reserve(ids.size());
    std::int64_t gain = 0;
    for (std::uint32_t i : ids) {
      reps.push_back(cands[i].rep);
      gain += cands[i].gain;
    }
    const auto t = Clock::now();
    auto r = canon.run(g, reps);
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
  if (result && depth(*result) > max_depth) {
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
  local.total_ns = ns_since(t0);
  if (stats) *stats = local;
  return result;
}

}  // namespace aig
