#include "rewrite/rewrite.hpp"

#include <algorithm>
#include <chrono>

namespace aig {

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::uint32_t kShallowPriorityMaxAnds = 4096;
constexpr std::uint32_t kMaxCachedNodes = 4096;
std::uint64_t ns_since(Clock::time_point t) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
}
std::uint64_t lap(Clock::time_point& t) {
  const auto now = Clock::now();
  const auto d = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(now - t).count());
  t = now;
  return d;
}
}  // namespace

Result<Aig> RewriteEngine::round(const Aig& g, std::uint32_t max_depth, RewriteStats* stats,
                                bool zero_gain) {
  const auto start = stats ? Clock::now() : Clock::time_point{};
  auto result = batch(g, max_depth, stats, zero_gain, {});
  if (!zero_gain || !result || cands_.empty()) return result;

  const auto ands = g.num_ands();
  const bool small = small_frontier(ands, analysis_.depth);
  constexpr unsigned kNarrowBatches = 4;
  const unsigned limit = small ? kSmallFrontierBatches
      : narrow_frontier(ands, analysis_.depth) ? kNarrowBatches : 0;
  if (!limit || *result == g) return result;

  Aig prior;
  const Aig* previous = &g;
  for (unsigned i = 0; i < limit; ++i) {
    const auto active = affected_.update(*previous, *result, canon_.old_to_new(),
                                         analysis_.fanout, kSmallFrontierHops);
    if (std::ranges::none_of(active, [](auto mark) { return mark != 0; })) break;
    RewriteStats follow;
    auto next = batch(*result, max_depth, stats ? &follow : nullptr, true, active);
    if (!next) return next;
    const bool shrank = next->num_ands() < result->num_ands();
    if (stats) {
      stats->analyze_ns += follow.analyze_ns;
      stats->cuts_ns += follow.cuts_ns;
      stats->eval_ns += follow.eval_ns;
      stats->select_ns += follow.select_ns;
      stats->candidates += follow.candidates;
      stats->eval += follow.eval;
      stats->select += follow.select;
      if (!shrank) {
        follow.commit.committed = 0;
        follow.commit.gain_sum = 0;
      }
      stats->commit += follow.commit;
    }
    if (!shrank) break;
    prior = std::move(*result);
    previous = &prior;
    result = std::move(next);
  }
  if (stats) stats->total_ns = ns_since(start);
  return result;
}

Result<Aig> RewriteEngine::batch(const Aig& g, std::uint32_t max_depth, RewriteStats* stats,
                                 bool zero_gain, std::span<const std::uint8_t> active) {
  const auto start = Clock::now();
  const auto mode = zero_gain ? 1 : 0;
  const bool same_snapshot = active.empty() && no_candidates_.graph == g;
  if (!stats && same_snapshot && no_candidates_.bounds[mode] == max_depth) {
    cands_.clear();
    return g;
  }
  RewriteStats local;
  auto t = start;
  analyze(g, analysis_, cpu_, layers_);
  local.analyze_ns = lap(t);
  if (max_depth < analysis_.depth) {
    local.total_ns = local.analyze_ns;
    if (stats) *stats = local;
    return std::unexpected(Error{ErrorCode::kInvalidGraph,
                                 "max depth is below the current depth"});
  }
  cut_required_.clear();
  if (!active.empty()) {
    cut_required_.assign(active.begin(), active.end());
    // Preserve the normal cuts of each requested root by rebuilding its
    // dependencies in the new graph before visiting that root.
    for (NodeId id = g.num_nodes(); id-- > g.first_and();) {
      if (!cut_required_[id]) continue;
      cut_required_[lit_id(g.fanin0[id])] = 1;
      cut_required_[lit_id(g.fanin1[id])] = 1;
    }
  }
  enumerate_cuts(g, analysis_, cuts_, cpu_, layers_, cut_required_);
  local.cuts_ns = lap(t);
  evaluate(g, analysis_, cuts_, max_depth, cands_, local.eval, cpu_, zero_gain, active);
  local.eval_ns = lap(t);
  local.candidates = static_cast<std::uint32_t>(cands_.size());
  if (cands_.empty()) {
    // Bound the copied fanin arrays, including the PI entries.
    if (active.empty() && g.num_nodes() <= kMaxCachedNodes) {
      if (!same_snapshot) {
        no_candidates_.bounds = {};
        no_candidates_.graph = g;
      }
      no_candidates_.bounds[mode] = max_depth;
    }
    if (stats) {
      local.total_ns = ns_since(start);
      *stats = local;
    }
    return g;
  }
  // Reordering large zero-gain batches can extend rewrite -z convergence.
  const bool favor_shallow =
      zero_gain && g.num_ands() <= kShallowPriorityMaxAnds && local.eval.total_gain == 0;
  const SelectOptions selection{.prefer_smaller_footprint = zero_gain,
                                .prefer_shallower_roots = favor_shallow};
  selector_.rounds(cands_, g.num_nodes(), chosen_, selection, &local.select, &cpu_);
  local.select_ns = lap(t);
  auto result = commit(canon_, g, cands_, chosen_, analysis_.level, max_depth, &local.commit,
                       analysis_.rev_level);
  local.total_ns = ns_since(start);
  if (stats) *stats = local;
  return result;
}

}  // namespace aig
