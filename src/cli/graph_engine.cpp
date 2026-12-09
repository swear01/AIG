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
  // Checkpoints belong to the graph that was read before.
  host_checkpoints_.clear();
  return {};
}

Result<> GraphEngine::checkpoint(const std::string& name) {
  if (!has_graph()) return no_graph();
  if (resident_.checkpoint) {
    if (graph_) {
      // The device keeps every checkpoint, so a host graph is published there first.
      if (!resident_.adopt) return std::unexpected(std::string("checkpoint is not available"));
      auto adopted = resident_.adopt(*graph_);
      if (!adopted) return std::unexpected(adopted.error());
      publish_resident(*adopted);
    }
    return resident_.checkpoint(name);
  }
  if (!graph_) return std::unexpected(std::string("checkpoint is not available"));
  const auto current = host_depth_ ? *host_depth_ : depth(*graph_);
  host_checkpoints_.insert_or_assign(name, HostCheckpoint{*graph_, current});
  return {};
}

Result<> GraphEngine::restore(const std::string& name) {
  if (resident_.restore) {
    if (!resident_stats_) return std::unexpected("no checkpoint named '" + name + "'");
    auto restored = resident_.restore(name);
    if (!restored) return std::unexpected(restored.error());
    // Only a resident snapshot can hold checkpoints, so the shape is that of the current one.
    resident_stats_->ands = restored->ands;
    resident_stats_->depth = restored->depth;
    return {};
  }
  const auto it = host_checkpoints_.find(name);
  if (it == host_checkpoints_.end()) return std::unexpected("no checkpoint named '" + name + "'");
  graph_ = it->second.graph;
  host_depth_ = it->second.depth;
  return {};
}

Result<> GraphEngine::discard(const std::string& name) {
  if (resident_.discard) return resident_.discard(name);
  if (host_checkpoints_.erase(name) == 0)
    return std::unexpected("no checkpoint named '" + name + "'");
  return {};
}

Result<CheckpointList> GraphEngine::checkpoints() {
  if (resident_.checkpoints) return resident_.checkpoints();
  CheckpointList list;
  const auto bytes = [](const Aig& g) {
    return std::uint64_t{sizeof(Lit)} * (2 * std::uint64_t{g.num_nodes()} + g.num_pos());
  };
  for (const auto& [name, saved] : host_checkpoints_) {
    list.lines.push_back({.name = name, .ands = saved.graph.num_ands(), .depth = saved.depth,
                          .bytes = bytes(saved.graph), .storage = "full"});
    list.total_bytes += bytes(saved.graph);
  }
  if (graph_) list.graph_bytes = bytes(*graph_);
  return list;
}

Result<std::uint32_t> GraphEngine::depth_bound(std::optional<std::uint32_t> requested) const {
  const auto current = resident_stats_ ? static_cast<std::uint32_t>(resident_stats_->depth)
                      : host_depth_ ? *host_depth_ : depth(*graph_);
  if (!requested) return std::max(read_depth_, current);
  if (*requested < current) {
    return std::unexpected("--max-depth " + std::to_string(*requested) +
                           " is below the current depth " + std::to_string(current));
  }
  return *requested;
}

Result<> GraphEngine::rewrite(const RewriteOptions& options) {
  if (!has_graph()) return no_graph();
  if (!rewrite_fn_ && !resident_.rewrite)
    return std::unexpected(std::string("rewrite is not available"));
  auto bound = depth_bound(options.max_depth);
  if (!bound) return std::unexpected(bound.error());
  if (resident_.rewrite) {
    auto next = resident_.rewrite(graph_ ? &*graph_ : nullptr, *bound, options.rounds,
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
    auto next = rewrite_fn_(in, *bound, options.zero_gain);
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

Result<> GraphEngine::resub(const ResubOptions& options) {
  if (!has_graph()) return no_graph();
  if (!resub_fn_ && !resident_.resub) return std::unexpected("resub is not available");
  auto bound = depth_bound(options.max_depth);
  if (!bound) return std::unexpected(bound.error());
  if (resident_.resub) {
    auto next = resident_.resub(graph_ ? &*graph_ : nullptr, *bound, options);
    if (!next) return std::unexpected(next.error());
    publish_resident(*next);
    return {};
  }

  std::optional<Aig> downloaded;
  if (resident_stats_) {
    if (!resident_.download) return std::unexpected("resident download is not available");
    auto snapshot = resident_.download();
    if (!snapshot) return std::unexpected(snapshot.error());
    downloaded.emplace(std::move(*snapshot));
  }
  auto next = resub_fn_(downloaded ? *downloaded : *graph_, *bound, options);
  if (!next) return std::unexpected(next.error());
  if (auto ok = check_topological(*next); !ok) return std::unexpected(ok.error().message);
  host_depth_.reset();
  if (resident_.rewrite) host_depth_ = depth(*next);
  if (resident_stats_ && resident_.reset) resident_.reset();
  resident_stats_.reset();
  graph_ = std::move(*next);
  return {};
}

Result<> GraphEngine::fraig(const FraigOptions& options, std::string* report) {
  if (!has_graph()) return no_graph();
  // The pass exists on the device only.
  if (!resident_.fraig) return std::unexpected("fraig requires --backend gpu");
  auto bound = depth_bound(options.max_depth);
  if (!bound) return std::unexpected(bound.error());
  auto next = resident_.fraig(graph_ ? &*graph_ : nullptr, *bound, options, report);
  if (!next) return std::unexpected(next.error());
  publish_resident(*next);
  return {};
}

Result<> GraphEngine::sop_balance(const SopBalanceOptions& options, std::string* report) {
  if (!has_graph()) return no_graph();
  // The pass exists on the device only.
  if (!resident_.sop_balance) return std::unexpected("rewrite -d requires --backend gpu");
  auto bound = depth_bound(options.max_depth);
  if (!bound) return std::unexpected(bound.error());
  auto next = resident_.sop_balance(graph_ ? &*graph_ : nullptr, *bound, options, report);
  if (!next) return std::unexpected(next.error());
  publish_resident(*next);
  return {};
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
