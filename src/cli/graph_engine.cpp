#include <algorithm>
#include <optional>

#include "aig/aiger.hpp"
#include "engine.hpp"

namespace aig::cli {

namespace {
std::unexpected<std::string> no_graph() { return std::unexpected(std::string("no AIG loaded")); }
}  // namespace

Result<> GraphEngine::read(const std::filesystem::path& input) {
  auto g = read_aiger_file(input);
  if (!g) return std::unexpected(g.error().message);
  read_depth_ = depth(*g);
  host_depth_ = read_depth_;
  if (resident_stats_ && resident_.reset) resident_.reset();
  resident_stats_.reset();
  graph_ = std::move(*g);
  return {};
}

Result<> GraphEngine::rewrite(const RewriteOptions& options) {
  if (!has_graph()) return no_graph();
  if (!rewrite_fn_ && !resident_.rewrite)
    return std::unexpected(std::string("rewrite is not available"));
  const auto current = resident_stats_ ? static_cast<std::uint32_t>(resident_stats_->depth)
                                       : host_depth_ ? *host_depth_ : depth(*graph_);
  std::uint32_t bound = std::max(read_depth_, current);
  if (options.max_depth) {
    if (*options.max_depth < current) {
      return std::unexpected("--max-depth " + std::to_string(*options.max_depth) +
                             " is below the current depth " + std::to_string(current));
    }
    bound = *options.max_depth;
  }
  if (resident_.rewrite) {
    auto next = resident_.rewrite(graph_ ? &*graph_ : nullptr, bound, options.rounds,
                                  options.zero_gain);
    if (!next) return std::unexpected(next.error());
    publish_resident(*next);
    return {};
  }
  // Each round starts from the previous result; the old snapshot stays on
  // error. Rounds with 0 stop at the first round that removes no AND.
  std::optional<Aig> work;
  for (std::uint32_t round = 0; options.rounds == 0 || round < options.rounds; ++round) {
    const Aig& in = work ? *work : *graph_;
    auto next = rewrite_fn_(in, bound, options.zero_gain);
    if (!next) return std::unexpected(next.error());
    if (auto ok = check_topological(*next); !ok) return std::unexpected(ok.error().message);
    // A later round never replaces a better graph with a larger one.
    if (work && next->num_ands() > in.num_ands()) break;
    const bool progress = next->num_ands() < in.num_ands();
    work = std::move(*next);
    if (!progress) break;
  }
  host_depth_.reset();
  graph_ = std::move(*work);
  return {};
}

void GraphEngine::publish_resident(RewriteSummary summary) {
  if (graph_) resident_stats_ = Stats{.pis = graph_->num_pis, .pos = graph_->num_pos()};
  resident_stats_->ands = summary.ands;
  resident_stats_->depth = summary.depth;
  graph_.reset();
}

Result<> GraphEngine::rewrite_pair(const RewritePairOptions&) {
  if (!has_graph()) return no_graph();
  return std::unexpected(std::string("rewrite_pair is not implemented"));
}

Result<> GraphEngine::run() {
  if (!has_graph()) return no_graph();
  return {};
}

Result<Stats> GraphEngine::stats() {
  if (resident_stats_) return *resident_stats_;
  if (!graph_) return no_graph();
  return Stats{.ands = graph_->num_ands(),
               .depth = host_depth_ ? *host_depth_ : depth(*graph_),
               .pis = graph_->num_pis,
               .pos = graph_->num_pos()};
}

Result<> GraphEngine::write(const std::filesystem::path& output) {
  if (!has_graph()) return no_graph();
  const auto save = [&](const Aig& graph) -> Result<> {
    auto r = write_aiger_file(graph, output);
    if (!r) return std::unexpected(r.error().message);
    return {};
  };
  if (resident_stats_) {
    if (!resident_.download) return std::unexpected(std::string("resident download is not available"));
    auto snapshot = resident_.download();
    if (!snapshot) return std::unexpected(snapshot.error());
    return save(*snapshot);
  }
  return save(*graph_);
}

Result<> GraphEngine::finish() { return {}; }

}  // namespace aig::cli
