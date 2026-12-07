#include "gpu/rewrite.hpp"

#include <cstring>
#include <limits>

#include "balance/balance.hpp"
#include "balance_device.cuh"
#include "balance_ordered.cuh"
#include "commit.cuh"
#include "internal.cuh"

namespace aig::gpu {
namespace {

constexpr std::uint32_t kUploadTile = 1u << 20;

}  // namespace

detail::BalanceUpload::~BalanceUpload() {
  if (stream_) cudaStreamSynchronize(stream_);
  for (auto event : transferred_) {
    if (event) cudaEventDestroy(event);
  }
  if (staging_) cudaFreeHost(staging_);
  if (stream_) cudaStreamDestroy(stream_);
}

Status detail::BalanceUpload::prepare() {
  if (staging_) return {};
  if (!stream_) {
    if (auto status = check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                            "create balance copy stream"); !status) return status;
  }
  for (auto& event : transferred_) {
    if (!event) {
      if (auto status = check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                              "create balance copy event"); !status) return status;
    }
  }
  Lit* staging = nullptr;
  const auto bytes = transferred_.size() * 2 * kUploadTile * sizeof(Lit);
  const auto result = cudaHostAlloc(&staging, bytes, cudaHostAllocWriteCombined);
  if (result == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    return {};
  }
  if (auto status = check(result, "allocate pinned balance upload"); !status) return status;
  staging_ = staging;
  return {};
}

Status detail::BalanceUpload::link(const Aig& source, AigView graph, Lit* device, Lit* parents) {
  struct Tile {
    std::uint32_t begin;
    std::uint32_t count;
    bool outputs;
    cudaEvent_t ready;
  };
  const auto stage = [&](Lit* dst, Lit* pinned, const Lit* src, std::size_t words) {
    std::memcpy(pinned, src, words * sizeof(Lit));
    return check(cudaMemcpyAsync(dst, pinned, words * sizeof(Lit), cudaMemcpyHostToDevice, stream_),
                 "prefetch GPU AIG");
  };
  const auto link = [&](Tile tile) {
    if (auto status = check(cudaStreamWaitEvent(nullptr, tile.ready),
                            "wait for prefetched balance tile"); !status) return status;
    if (tile.outputs) {
      auto outputs = graph;
      outputs.pos += tile.begin;
      return link_balance_range(outputs, parents, 0, 0, tile.count);
    }
    const auto start = std::max(tile.begin, graph.first_and);
    const auto end = tile.begin + tile.count;
    return link_balance_range(graph, parents, start, end > start ? end - start : 0, 0);
  };

  const auto nodes = std::size_t{graph.node_count};
  std::size_t next_tile = 0;
  Tile previous{};
  for (const bool outputs : {false, true}) {
    const auto limit = outputs ? graph.po_count : graph.node_count;
    const auto* source_first = outputs ? source.pos.data() : source.fanin0.data();
    auto* dest_first = outputs ? device + 2 * nodes : device;
    for (std::uint32_t begin = 0; begin < limit;) {
      const auto slot = next_tile % transferred_.size();
      const auto event = transferred_[slot];
      const auto count = std::min(kUploadTile, limit - begin);
      auto* left = staging_ + slot * 2 * kUploadTile;
      if (next_tile >= transferred_.size()) {
        if (auto status = check(cudaEventSynchronize(event), "reuse pinned balance tile");
            !status) return status;
      }
      if (auto status = stage(dest_first + begin, left, source_first + begin, count);
          !status) return status;
      if (!outputs) {
        if (auto status = stage(device + nodes + begin, left + kUploadTile,
                                 source.fanin1.data() + begin, count); !status) return status;
      }
      if (auto status = check(cudaEventRecord(event, stream_), "record prefetched balance tile");
          !status) return status;
      // Queue the next copy before launching work on the preceding tile.
      if (previous.ready) {
        if (auto status = link(previous); !status) return status;
      }
      previous = {begin, count, outputs, event};
      ++next_tile;
      begin += count;
    }
  }
  return link(previous);
}

Status detail::BalanceUpload::finish() {
  return check(cudaStreamSynchronize(stream_), "finish balance upload");
}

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
  if (force_cpu || ands < min_gpu_ands_.value_or(kMinGpuAnds))
    return on_cpu();

  const auto free_slot = [&] {
    for (int slot = 0; slot < static_cast<int>(graphs_.size()); ++slot) {
      if (slot != published_ && slot != current) return slot;
    }
    std::unreachable();
  };
  constexpr std::uint32_t kOrderedBalanceAnds = 1u << 19;
  constexpr std::uint32_t kPrefetchBalanceAnds = 1u << 23;
  const Aig* prefetch = nullptr;
  if (current < 0) {
    current = free_slot();
    auto& graph = graphs_[current];
    if (ands >= kPrefetchBalanceAnds) {
      if (auto status = balance_upload_.prepare(); !status) return backend_error(status);
      if (balance_upload_.ready()) {
        if (host->pos.size() > std::numeric_limits<std::uint32_t>::max())
          return invalid("too many primary outputs for GPU balance");
        const auto nodes = host->num_nodes();
        if (auto status = graph.storage_.reserve(2 * std::size_t{nodes} + host->num_pos());
            !status) return backend_error(status);
        const auto* data = graph.storage_.data();
        graph.set_resident({data, data + nodes, data + 2 * std::size_t{nodes}, nodes,
                            host->first_and(), host->num_pos()}, old_depth);
        prefetch = host;
      }
    }
    if (!prefetch) {
      if (auto status = upload_resident(*host, graph); !status) return backend_error(status);
    }
  }
  bool revisit_sharing = false;
  for (unsigned round = 0; round < 2; ++round) {
    auto& graph = graphs_[current];
    const auto g = graph.view();
    const auto graph_ands = g.node_count - g.first_and;
    if (!graph_ands) break;
    bool use_ordered = !revisit_sharing && graph_ands >= kOrderedBalanceAnds;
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
                evaluator_.selected_, selection, selected, revisit_sharing); !status)
        return backend_error(status);
      // A profitable local revisit can interact with oversized trees, which
      // the replacement planner cannot represent.
      use_ordered = selected.oversized != 0 && (!revisit_sharing || selected.winners != 0);
      if (!use_ordered) {
        if (!selected.winners) break;
        host_commit_.graph = &analysis_.host_graph_;
        host_commit_.timing = &analysis_.host_analysis_;
        host_commit = &host_commit_;
      }
    }
    if (use_ordered) {
      std::uint32_t leaves = 0;
      const auto link = [&](Lit* parents) {
        if (prefetch) return balance_upload_.link(*prefetch, g, graph.storage_.data(), parents);
        return detail::link_balance_range(g, parents, g.first_and, graph_ands, g.po_count);
      };
      const auto prepared = detail::prepare_balance(g, evaluator_.selected_, scan_scratch_, ordered,
                                                    leaves, link);
      if (prefetch) {
        // Drain even when preparation failed before attaching a dependency for every copy.
        if (auto status = balance_upload_.finish(); !status) return backend_error(status);
        prefetch = nullptr;
      }
      if (!prepared) return backend_error(prepared);
      if (!leaves) break;
      // The leaf total signals a nonempty rebuild to shared compaction.
      selection = {nullptr, ordered.offsets + g.node_count, nullptr, nullptr};
      ordered.prefer_sharing = prefer_sharing;
    }

    const auto slot = free_slot();
    auto& next = graphs_[slot];
    AigView view;
    detail::CommitResult stats;
    auto& commit_scratch =
        graph_ands >= detail::kSparseCandidateAnds ? evaluator_.results_ : commit_scratch_;
    const auto rebuild = [&] {
      return detail::commit_device(g, timing, selection, graph.depth(), max_depth,
              detail::DepthRetry::none, commit_scratch, scan_scratch_, next.storage_, view, stats,
              host_commit, false, use_ordered ? &ordered : nullptr);
    };
    if (auto status = rebuild(); !status) return backend_error(status);
    if (use_ordered && prefer_sharing && stats.depth > max_depth) {
      ordered.prefer_sharing = false;
      if (auto status = rebuild(); !status) return backend_error(status);
    }
    if (revisit_sharing && !use_ordered &&
        (stats.unresolved || stats.depth > graph.depth() || view.node_count > g.node_count ||
         (stats.depth == graph.depth() && view.node_count == g.node_count)))
      break;
    if (stats.unresolved || stats.depth > max_depth)
      return invalid("GPU balance could not commit within --max-depth");
    next.set_resident(view, stats.depth);
    if (host_commit && host_commit->has_ordered) {
      std::swap(analysis_.host_graph_, host_commit->ordered);
      analysis_.host_revision_ = next.revision_;
    }
    current = slot;
    if (use_ordered) {
      // The first rebuild can expose new pairs. Revisit only trees with a
      // locally better plan and use ordinary replacement commit for those roots.
      revisit_sharing = !prefer_sharing && graph_ands >= kOrderedBalanceAnds &&
                       graph_ands < 2 * kOrderedBalanceAnds &&
                       graph.depth() >= 128 && graph.depth() < 1024;
      if (!revisit_sharing) break;
    }
  }

  if (ands >= detail::kSparseCandidateAnds) {
    if (auto status = evaluator_.release_pass(); !status) return backend_error(status);
    if (auto status = scan_scratch_.discard(); !status) return backend_error(status);
  }
  published_ = current;
  host_.reset();
  const auto view = graphs_[current].view();
  return Snapshot{view.node_count - view.first_and, graphs_[current].depth()};
}

}  // namespace aig::gpu
