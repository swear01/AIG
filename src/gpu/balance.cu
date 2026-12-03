#include "gpu/rewrite.hpp"

#include "balance/balance.hpp"
#include "balance_device.cuh"
#include "commit.cuh"
#include "internal.cuh"

namespace aig::gpu {

Result<Snapshot> RewriteEngine::balance(const Aig* input, std::uint32_t max_depth,
                                        bool prefer_sharing) {
  auto next = balance_impl(input, max_depth, prefer_sharing);
  if (!next) cudaStreamSynchronize(nullptr);
  return next;
}

Result<Snapshot> RewriteEngine::balance_impl(const Aig* input, std::uint32_t max_depth,
                                             bool prefer_sharing) {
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
    std::optional<Aig> downloaded;
    if (!host) {
      auto copy = download();
      if (!copy) return std::unexpected(copy.error());
      downloaded = std::move(*copy);
    }
    auto balanced = aig::balance(host ? *host : *downloaded, max_depth, prefer_sharing,
                                 balance_cpu_);
    if (!balanced) return std::unexpected(balanced.error());
    if (downloaded && *balanced == *downloaded) return Snapshot{ands, old_depth};
    host_depth_ = depth(*balanced);
    host_ = std::move(*balanced);
    published_ = -1;
    return Snapshot{host_->num_ands(), host_depth_};
  };
  constexpr std::uint32_t kMinBalanceGpuAnds = 8192;
  if (ands < min_gpu_ands_.value_or(kMinBalanceGpuAnds) || medium_cpu({ands, old_depth}))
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
  // The first batch changes the leaf arrival times and available shared
  // pairs. A second batch uses the newly committed device snapshot.
  for (unsigned round = 0; round < 2; ++round) {
    auto& graph = graphs_[current];
    if (graph.view().node_count == graph.view().first_and) break;
    if (auto status = analyze_resident(graph, analysis_); !status) return backend_error(status);

    SelectedView selection;
    detail::BalanceSelectionStats selected;
    if (auto status = detail::prepare_balance_candidates(graph.view(), analysis_.view(),
              prefer_sharing, balance_scratch_, selection, selected); !status)
      return backend_error(status);
    if (selected.oversized) return on_cpu();
    if (selected.winners == 0) break;

    const auto slot = free_slot();
    auto& next = graphs_[slot];
    host_commit_.graph = &analysis_.host_graph_;
    host_commit_.timing = &analysis_.host_analysis_;
    AigView view;
    detail::CommitResult stats;
    if (auto status = detail::commit_device(graph.view(), analysis_.view(), selection,
              graph.depth(), max_depth, detail::DepthRetry::none, commit_scratch_,
              scan_scratch_, next.storage_, view, stats, &host_commit_); !status)
      return backend_error(status);
    if (stats.unresolved || stats.depth > max_depth)
      return invalid("GPU balance could not commit within --max-depth");
    next.set_resident(view, stats.depth);
    if (host_commit_.has_ordered) {
      std::swap(analysis_.host_graph_, host_commit_.ordered);
      analysis_.host_revision_ = next.revision_;
    }
    current = slot;
  }

  published_ = current;
  host_.reset();
  const auto view = graphs_[current].view();
  return Snapshot{view.node_count - view.first_and, graphs_[current].depth()};
}

}  // namespace aig::gpu
