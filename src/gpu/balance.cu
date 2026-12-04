#include "gpu/rewrite.hpp"

#include "balance/balance.hpp"
#include "balance_device.cuh"
#include "balance_ordered.cuh"
#include "commit.cuh"
#include "internal.cuh"

namespace aig::gpu {

Result<Snapshot> RewriteEngine::balance(const Aig* input, std::uint32_t max_depth,
                                        bool prefer_sharing) {
  return with_memory_fallback([&](bool force_cpu) {
    return balance_impl(input, max_depth, prefer_sharing, force_cpu);
  });
}

Result<Snapshot> RewriteEngine::balance_impl(const Aig* input, std::uint32_t max_depth,
                                             bool prefer_sharing, bool force_cpu) {
  const auto invalid = [](std::string message) {
    return std::unexpected(Error{ErrorCode::kInvalidGraph, std::move(message)});
  };
  const auto backend_error = [](const Status& status) {
    return std::unexpected(Error{ErrorCode::kUnsupported, status.error()});
  };
  int current = input ? -1 : published_;
  const Aig* host = input ? input : (host_ ? &*host_ : nullptr);
  if (current < 0 && !host) return invalid("GPU balance has no snapshot");
  if (input) {
    if (auto valid = check_topological(*input); !valid) return std::unexpected(valid.error());
  }
  const auto ands = current >= 0 ? graphs_[current].view().node_count -
                                   graphs_[current].view().first_and : host->num_ands();
  const auto old_depth = current >= 0 ? graphs_[current].depth() :
                         input ? depth(*input) : host_depth_;
  if (max_depth < old_depth) return invalid("max depth is below the current depth");

  const auto on_cpu = [&]() -> Result<Snapshot> {
    const Aig* source = host;
    if (!source) {
      auto snapshot = download_current();
      if (!snapshot) return std::unexpected(snapshot.error());
      source = *snapshot;
    }
    auto balanced = aig::balance(*source, max_depth, prefer_sharing, balance_cpu_);
    if (!balanced) return std::unexpected(balanced.error());
    if (!host && *balanced == *source) return Snapshot{ands, old_depth};
    host_depth_ = depth(*balanced);
    host_ = std::move(*balanced);
    published_ = -1;
    return Snapshot{host_->num_ands(), host_depth_};
  };
  constexpr std::uint32_t kMinBalanceGpuAnds = 8192;
  if (force_cpu || ands < min_gpu_ands_.value_or(kMinBalanceGpuAnds) ||
      medium_cpu({ands, old_depth}))
    return on_cpu();

  const auto free_slot = [&] {
    for (int slot = 0; slot < static_cast<int>(graphs_.size()); ++slot) {
      if (slot != published_ && slot != current) return slot;
    }
    std::unreachable();
  };
  if (current < 0) {
    current = free_slot();
    if (auto status = upload_resident(*host, graphs_[current]); !status)
      return backend_error(status);
  }
  constexpr std::uint32_t kOrderedBalanceAnds = 1u << 19;
  for (unsigned round = 0; round < 2; ++round) {
    auto& graph = graphs_[current];
    const auto g = graph.view();
    const auto graph_ands = g.node_count - g.first_and;
    if (!graph_ands) break;
    bool use_ordered = graph_ands >= kOrderedBalanceAnds;
    SelectedView selection;
    AnalysisView timing;
    detail::BalanceView ordered;
    detail::HostCommit* host_commit = nullptr;
    evaluator_.selected_view_ = {};
    if (!use_ordered) {
      if (auto status = analyze_current(graph); !status) return backend_error(status);
      timing = analysis_.view();
      detail::BalanceSelectionStats selected;
      if (auto status = detail::prepare_balance_candidates(g, timing, prefer_sharing,
                evaluator_.selected_, selection, selected); !status) return backend_error(status);
      use_ordered = selected.oversized != 0;
      if (!use_ordered) {
        if (!selected.winners) break;
        host_commit_.graph = &analysis_.host_graph_;
        host_commit_.timing = &analysis_.host_analysis_;
        host_commit = &host_commit_;
      }
    }
    if (use_ordered) {
      std::uint32_t leaves = 0;
      if (auto status = detail::prepare_balance(g, evaluator_.selected_, scan_scratch_, ordered,
                                               leaves); !status) return backend_error(status);
      if (!leaves) break;
      // The leaf total signals a nonempty rebuild to shared compaction.
      selection = {nullptr, ordered.offsets + g.node_count, nullptr, nullptr};
      ordered.prefer_sharing = prefer_sharing;
    }

    const auto slot = free_slot();
    auto& next = graphs_[slot];
    AigView view;
    detail::CommitResult stats;
    const auto rebuild = [&] {
      return detail::commit_device(g, timing, selection, graph.depth(), max_depth,
              detail::DepthRetry::none, commit_scratch_, scan_scratch_, next.storage_, view, stats,
              host_commit, false, false, use_ordered ? &ordered : nullptr);
    };
    if (auto status = rebuild(); !status) return backend_error(status);
    if (use_ordered && prefer_sharing && stats.depth > max_depth) {
      ordered.prefer_sharing = false;
      if (auto status = rebuild(); !status) return backend_error(status);
    }
    if (stats.unresolved || stats.depth > max_depth)
      return invalid("GPU balance could not commit within --max-depth");
    next.set_resident(view, stats.depth);
    if (host_commit && host_commit->has_ordered) {
      std::swap(analysis_.host_graph_, host_commit->ordered);
      analysis_.host_revision_ = next.revision_;
    }
    current = slot;
    if (use_ordered) {
      // Revisit sharing once on midsize graphs with enough levels for more
      // shared pairs to become visible after the first rebuild.
      const bool revisit = !prefer_sharing && graph_ands >= kOrderedBalanceAnds &&
                           graph_ands < 2 * kOrderedBalanceAnds &&
                           graph.depth() >= 128 && graph.depth() < 1024;
      if (!revisit) break;
    }
  }

  published_ = current;
  host_.reset();
  const auto view = graphs_[current].view();
  return Snapshot{view.node_count - view.first_and, graphs_[current].depth()};
}

}  // namespace aig::gpu
