#include <algorithm>
#include <optional>

#include "aig/aiger.hpp"
#include "engine.hpp"

namespace aig::cli {

namespace {
std::unexpected<std::string> no_graph() { return std::unexpected(std::string("no AIG loaded")); }
std::unexpected<std::string> unavailable(const char* what) {
  return std::unexpected(std::string(what) + " is not available");
}
}  // namespace

Result<> GraphEngine::load_device(const Aig& raw) {
  if (!device_.load) return unavailable("device load");
  const Stats shape{.pis = raw.num_pis, .pos = raw.num_pos()};
  // Success replaces the device snapshot and its checkpoints; an error leaves them.
  auto loaded = device_.load(raw);
  if (!loaded) return std::unexpected(loaded.error());
  graph_.reset();
  device_stats_ = shape;
  device_stats_->ands = loaded->ands;
  device_stats_->depth = loaded->depth;
  read_depth_ = loaded->depth;
  return {};
}

Result<> GraphEngine::read(const std::filesystem::path& input) {
  if (device_.load) {
    auto raw = parse_aiger_file(input);
    if (!raw) return std::unexpected(raw.error().message);
    return load_device(*raw);
  }
  auto g = read_aiger_file(input);
  if (!g) return std::unexpected(g.error().message);
  read_depth_ = depth(*g);
  // The device snapshot and its checkpoints belong to the graph that was read before. The
  // pass workspaces outlive the snapshot, so the backend sees the new size on every read.
  if (device_.reset) device_.reset(g->num_nodes());
  device_stats_.reset();
  graph_ = std::move(*g);
  return {};
}

std::uint32_t GraphEngine::current_depth() const {
  return device_stats_ ? static_cast<std::uint32_t>(device_stats_->depth) : read_depth_;
}

Result<std::uint32_t> GraphEngine::depth_bound(std::optional<std::uint32_t> requested) const {
  const auto current = current_depth();
  if (!requested) return std::max(read_depth_, current);
  if (*requested < current) {
    return std::unexpected("--max-depth " + std::to_string(*requested) +
                           " is below the current depth " + std::to_string(current));
  }
  return *requested;
}

void GraphEngine::publish(RewriteSummary summary) {
  if (graph_) device_stats_ = Stats{.pis = graph_->num_pis, .pos = graph_->num_pos()};
  device_stats_->ands = summary.ands;
  device_stats_->depth = summary.depth;
  graph_.reset();
}

template <class Pass>
Result<> GraphEngine::run_pass(const Pass& pass) {
  auto next = pass(graph_ ? &*graph_ : nullptr);
  if (!next) return std::unexpected(next.error());
  publish(*next);
  return {};
}

Result<> GraphEngine::rewrite(const RewriteOptions& options) {
  if (!has_graph()) return no_graph();
  if (!device_.rewrite) return unavailable("rewrite");
  auto bound = depth_bound(options.max_depth);
  if (!bound) return std::unexpected(bound.error());
  return run_pass([&](const Aig* g) {
    return device_.rewrite(g, *bound, options.rounds, options.zero_gain);
  });
}

Result<> GraphEngine::balance(const BalanceOptions& options) {
  if (!has_graph()) return no_graph();
  if (!device_.balance) return unavailable("balance");
  auto bound = depth_bound(options.max_depth);
  if (!bound) return std::unexpected(bound.error());
  return run_pass([&](const Aig* g) { return device_.balance(g, *bound, options.prefer_sharing); });
}

Result<> GraphEngine::refactor(const RefactorOptions& options) {
  if (!has_graph()) return no_graph();
  if (!device_.refactor) return unavailable("refactor");
  const auto current = current_depth();
  if (options.max_depth && *options.max_depth < current) {
    return std::unexpected("--max-depth " + std::to_string(*options.max_depth) +
                           " is below the current depth " + std::to_string(current));
  }
  const auto bound = options.allow_deeper
      ? options.max_depth.value_or(std::max(read_depth_, current)) : current;
  return run_pass([&](const Aig* g) {
    return device_.refactor(g, bound, options.max_leaves, options.zero_gain, options.dc_support);
  });
}

Result<> GraphEngine::rewrite_pair(const RewritePairOptions&) {
  if (!has_graph()) return no_graph();
  return std::unexpected(std::string("rewrite_pair is not implemented"));
}

Result<> GraphEngine::resub(const ResubOptions& options) {
  if (!has_graph()) return no_graph();
  if (!device_.resub) return unavailable("resub");
  auto bound = depth_bound(options.max_depth);
  if (!bound) return std::unexpected(bound.error());
  return run_pass([&](const Aig* g) { return device_.resub(g, *bound, options); });
}

Result<> GraphEngine::rewire(const RewireOptions& options, std::string* report) {
  if (!has_graph()) return no_graph();
  if (!device_.rewire) return unavailable("rewire");
  auto bound = depth_bound(options.max_depth);
  if (!bound) return std::unexpected(bound.error());
  return run_pass([&](const Aig* g) { return device_.rewire(g, *bound, options, report); });
}

Result<> GraphEngine::fraig(const FraigOptions& options, std::string* report) {
  if (!has_graph()) return no_graph();
  if (!device_.fraig) return unavailable("fraig");
  auto bound = depth_bound(options.max_depth);
  if (!bound) return std::unexpected(bound.error());
  return run_pass([&](const Aig* g) { return device_.fraig(g, *bound, options, report); });
}

Result<> GraphEngine::sop_balance(const SopBalanceOptions& options, std::string* report) {
  if (!has_graph()) return no_graph();
  if (!device_.sop_balance) return unavailable(options.area ? "restructure --area" : "restructure");
  auto bound = depth_bound(options.max_depth);
  if (!bound) return std::unexpected(bound.error());
  return run_pass([&](const Aig* g) { return device_.sop_balance(g, *bound, options, report); });
}

Result<> GraphEngine::checkpoint(const std::string& name) {
  if (!has_graph()) return no_graph();
  if (!device_.checkpoint) return unavailable("checkpoint");
  if (graph_) {
    if (!device_.adopt) return std::unexpected("checkpoint needs a device snapshot");
    // The device keeps every checkpoint, so a host graph is published there first.
    auto adopted = device_.adopt(*graph_);
    if (!adopted) return std::unexpected(adopted.error());
    publish(*adopted);
  }
  return device_.checkpoint(name);
}

Result<> GraphEngine::restore(const std::string& name) {
  if (!device_.restore) return unavailable("restore");
  if (!device_stats_) return std::unexpected("no checkpoint named '" + name + "'");
  auto restored = device_.restore(name);
  if (!restored) {
    // A failed restore leaves the graph it started from, unless undoing it failed too; the
    // stats follow whatever is published.
    if (device_.current) {
      if (auto now = device_.current()) {
        device_stats_->ands = now->ands;
        device_stats_->depth = now->depth;
      } else {
        device_stats_.reset();  // nothing is published any more: no graph, not the old shape
      }
    }
    return std::unexpected(restored.error());
  }
  // Only a device snapshot holds checkpoints, so the shape is that of the current one.
  device_stats_->ands = restored->ands;
  device_stats_->depth = restored->depth;
  return {};
}

Result<> GraphEngine::discard(const std::string& name) {
  if (!device_.discard) return unavailable("discard");
  return device_.discard(name);
}

Result<CheckpointList> GraphEngine::checkpoints() {
  if (!device_.checkpoints) return unavailable("checkpoints");
  auto list = device_.checkpoints();
  // A graph read since the last pass is still on the host; report its size instead.
  if (graph_)
    list.graph_bytes = full_graph_bytes(graph_->num_nodes(), graph_->num_pos());
  return list;
}

Result<> GraphEngine::run() {
  if (!has_graph()) return no_graph();
  return {};
}

Result<Stats> GraphEngine::stats() {
  if (device_stats_) return *device_stats_;
  if (!graph_) return no_graph();
  return Stats{.ands = graph_->num_ands(), .depth = read_depth_, .pis = graph_->num_pis,
               .pos = graph_->num_pos()};
}

Result<> GraphEngine::write(const std::filesystem::path& output) {
  if (!has_graph()) return no_graph();
  const auto save = [&](const Aig& graph) -> Result<> {
    auto r = write_aiger_file(graph, output);
    if (!r) return std::unexpected(r.error().message);
    return {};
  };
  if (graph_) return save(*graph_);
  if (!device_.download) return unavailable("device download");
  auto snapshot = device_.download();
  if (!snapshot) return std::unexpected(snapshot.error());
  return save(*snapshot);
}

Result<> GraphEngine::finish() { return {}; }

}  // namespace aig::cli
