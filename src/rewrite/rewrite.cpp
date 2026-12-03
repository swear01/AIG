#include "rewrite/rewrite.hpp"

#include <chrono>

namespace aig {

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::uint32_t kShallowPriorityMaxAnds = 4096;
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
  const auto same_snapshot = unchanged_ == g;
  if (!stats && same_snapshot && unchanged_bounds_[zero_gain] == max_depth) return g;
  RewriteStats local;
  const auto start = Clock::now();
  auto t = start;
  analyze(g, analysis_, cpu_, layers_);
  local.analyze_ns = lap(t);
  if (max_depth < analysis_.depth) {
    local.total_ns = local.analyze_ns;
    if (stats) *stats = local;
    return std::unexpected(Error{ErrorCode::kInvalidGraph,
                                 "max depth is below the current depth"});
  }
  enumerate_cuts(g, analysis_, cuts_, cpu_, layers_);
  local.cuts_ns = lap(t);
  evaluate(g, analysis_, cuts_, max_depth, cands_, local.eval, cpu_, zero_gain);
  local.eval_ns = lap(t);
  local.candidates = static_cast<std::uint32_t>(cands_.size());
  if (cands_.empty()) {
    if (!stats && g.num_nodes() <= 4096) {
      if (!same_snapshot) {
        unchanged_ = g;
        unchanged_bounds_ = {};
      }
      unchanged_bounds_[zero_gain] = max_depth;
    }
    local.total_ns = local.analyze_ns + local.cuts_ns + local.eval_ns;
    if (stats) *stats = local;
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
  local.total_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
  if (stats) *stats = local;
  return result;
}

}  // namespace aig
