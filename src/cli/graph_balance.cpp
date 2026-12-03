#include <algorithm>

#include "balance/balance.hpp"
#include "engine.hpp"

namespace aig::cli {

Result<> GraphEngine::balance(const BalanceOptions& options) {
  if (!has_graph()) return std::unexpected("no AIG loaded");
  const auto current = resident_stats_ ? static_cast<std::uint32_t>(resident_stats_->depth)
                                       : host_depth_ ? *host_depth_ : depth(*graph_);
  const auto bound = options.max_depth.value_or(std::max(read_depth_, current));
  if (bound < current) {
    return std::unexpected("--max-depth " + std::to_string(bound) +
                           " is below the current depth " + std::to_string(current));
  }

  if (resident_.balance) {
    auto result = resident_.balance(graph_ ? &*graph_ : nullptr, bound, options.prefer_sharing);
    if (!result) return std::unexpected(result.error());
    if (graph_)
      resident_stats_ = Stats{.pis = graph_->num_pis, .pos = graph_->num_pos()};
    resident_stats_->ands = result->ands;
    resident_stats_->depth = result->depth;
    graph_.reset();
    return {};
  }
  if (!graph_) return std::unexpected("resident balance is not available");
  if (!balance_executor_) balance_executor_ = std::make_unique<CpuExecutor>(threads_);
  auto result = aig::balance(*graph_, bound, options.prefer_sharing, *balance_executor_);
  if (!result) return std::unexpected(result.error().message);
  host_depth_ = depth(*result);
  graph_ = std::move(*result);
  return {};
}

}  // namespace aig::cli
