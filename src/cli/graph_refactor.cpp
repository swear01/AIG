#include <algorithm>

#include "engine.hpp"

namespace aig::cli {

Result<> GraphEngine::refactor(const RefactorOptions& options) {
  if (!has_graph()) return std::unexpected("no AIG loaded");
  if (!refactor_fn_ && !resident_.refactor)
    return std::unexpected(std::string("refactor is not available"));
  const auto current = resident_stats_ ? static_cast<std::uint32_t>(resident_stats_->depth)
                                      : host_depth_ ? *host_depth_ : depth(*graph_);
  if (options.max_depth && *options.max_depth < current) {
    return std::unexpected("--max-depth " + std::to_string(*options.max_depth) +
                           " is below the current depth " + std::to_string(current));
  }
  const auto bound = options.allow_deeper
      ? options.max_depth.value_or(std::max(read_depth_, current)) : current;

  if (resident_.refactor) {
    auto next = resident_.refactor(graph_ ? &*graph_ : nullptr, bound, options.max_leaves,
                                   options.zero_gain);
    if (!next) return std::unexpected(next.error());
    publish_resident(*next);
    return {};
  }

  std::optional<Aig> downloaded;
  if (!graph_) {
    if (!resident_.download) return std::unexpected(std::string("resident download is not available"));
    auto snapshot = resident_.download();
    if (!snapshot) return std::unexpected(snapshot.error());
    downloaded = std::move(*snapshot);
  }
  auto next = refactor_fn_(graph_ ? *graph_ : *downloaded, bound, options.max_leaves, options.zero_gain);
  if (!next) return std::unexpected(next.error());
  if (auto ok = check_topological(*next); !ok) return std::unexpected(ok.error().message);
  host_depth_.reset();
  if (resident_.rewrite) host_depth_ = depth(*next);
  if (resident_stats_ && resident_.reset) resident_.reset();
  resident_stats_.reset();
  graph_ = std::move(*next);
  return {};
}

}  // namespace aig::cli
