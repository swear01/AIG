#include "gpu/rewrite.hpp"

#include <cstring>
#include <limits>

#include "balance_device.cuh"
#include "balance_ordered.cuh"
#include "commit.cuh"
#include "input.cuh"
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

Status detail::BalanceUpload::link(const Aig& source, AigView graph, Lit* device, Lit* parents,
                                   std::uint32_t* found) {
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
      if (auto status = check_order(graph, 0, 0, tile.begin, tile.count, found, nullptr); !status)
        return status;
      auto outputs = graph;
      outputs.pos += tile.begin;
      return link_balance_range(outputs, parents, 0, 0, tile.count);
    }
    if (auto status = check_order(graph, tile.begin, tile.count, 0, 0, found, nullptr); !status)
      return status;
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
  return tracked([&] {
    return with_memory_retry([&]() { return balance_impl(input, max_depth, prefer_sharing); });
  });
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
  if (current < 0 && !input) return invalid("GPU balance has no snapshot");
  if (current >= 0 && max_depth < graphs_[current].depth())
    return invalid("max depth is below the current depth");
  if (input) {
    if (auto shape = check_shape(*input); !shape) return std::unexpected(shape.error());
  }
  const auto ands = current >= 0 ? graphs_[current].view().node_count -
                                   graphs_[current].view().first_and : input->num_ands();

  const auto free_slot = [&] {
    for (int slot = 0; slot < static_cast<int>(graphs_.size()); ++slot) {
      if (slot != published_ && slot != current) return slot;
    }
    std::unreachable();
  };
  const Aig* prefetch = nullptr;
  if (current < 0) {
    current = free_slot();
    auto& graph = graphs_[current];
    // The prefetched ranges arrive while their parents are linked. Without an AND there is
    // nothing to link, so the outputs take the plain upload.
    if (ands) {
      if (auto status = balance_upload_.prepare(); !status) return backend_error(status);
    }
    if (ands && balance_upload_.ready()) {
      if (input->pos.size() > std::numeric_limits<std::uint32_t>::max())
        return invalid("too many primary outputs for GPU balance");
      const auto nodes = input->num_nodes();
      if (auto status = graph.storage_.reserve(
              detail::input_words(nodes, input->num_pos())); !status)
        return backend_error(status);
      const auto* data = graph.storage_.data();
      graph.set_resident({data, data + nodes, data + 2 * std::size_t{nodes}, nodes,
                          input->first_and(), input->num_pos()}, 0);
      prefetch = input;
      // The prefetch bypasses upload_input, so it records the size the same way.
      sized_nodes_ = std::max(sized_nodes_, nodes);
    }
    if (!prefetch) {
      if (auto uploaded = upload_input(*input, current); !uploaded)
        return std::unexpected(uploaded.error());
    }
  }
  auto& graph = graphs_[current];
  const auto g = graph.view();
  const auto graph_ands = g.node_count - g.first_and;
  // Set when the uploaded graph is out of order or deeper than the bound.
  std::optional<Error> rejected;
  if (input && !graph_ands) {
    // Without an AND every output is at level 0.
    if (auto admitted = admit_input(current, 0, max_depth); !admitted)
      return std::unexpected(admitted.error());
  }
  if (graph_ands) {
    evaluator_.selected_view_ = {};
    detail::BalanceView ordered;
    std::uint32_t leaves = 0, oversized = 0;
    const auto link = [&](Lit* parents, std::uint32_t* spare) -> Status {
      if (!prefetch) {
        if (auto status = detail::link_balance_range(g, parents, g.first_and, graph_ands,
                                                     g.po_count); !status) return status;
      }
      if (!input) return {};
      if (prefetch) {
        auto* data = graph.storage_.data();
        auto* found = data + 2 * std::size_t{g.node_count} + g.po_count;
        const auto queued = [&]() -> Status {
          if (auto status = detail::begin_order_check(found, nullptr); !status) return status;
          return balance_upload_.link(*prefetch, g, data, parents, found);
        }();
        // Drain even when a copy has no dependent kernel yet.
        const auto drained = balance_upload_.finish();
        if (!queued) return queued;
        if (!drained) return drained;
        if (auto ordered = detail::finish_order_check(g, found, nullptr); !ordered) {
          if (ordered.error().code != ErrorCode::kInvalidGraph)
            return std::unexpected(ordered.error().message);
          rejected = ordered.error();
          return std::unexpected(rejected->message);
        }
      }
      // The plan buffers behind the links are unused until the links are complete.
      std::uint32_t measured = 0;
      if (auto status = detail::measure_depth(g, spare, nullptr, measured); !status) return status;
      if (auto admitted = admit_input(current, measured, max_depth); !admitted) {
        rejected = admitted.error();
        return std::unexpected(rejected->message);
      }
      return {};
    };
    const auto prepared = detail::prepare_balance(
        g, evaluator_.selected_, scan_scratch_, ordered, leaves, oversized,
        input ? detail::depth_words(g.node_count) : 0, link);
    if (!prepared) {
      // An uploaded graph that did not get this far is not kept, whatever stopped it.
      if (input) {
        drop_input(current);
        static_cast<void>(evaluator_.selected_.discard());
      }
      if (rejected) return std::unexpected(*rejected);
      return backend_error(prepared);
    }

    SelectedView selection;
    AnalysisView timing;
    detail::RankedCommit* ranked = nullptr;
    bool should_rebuild = leaves != 0;
    if (oversized) {
      // The leaf total signals a nonempty rebuild to shared compaction.
      selection = {nullptr, ordered.offsets + g.node_count, nullptr, nullptr};
      ordered.prefer_sharing = prefer_sharing;
    } else if (should_rebuild) {
      if (auto status = analyze_current(graph); !status) return backend_error(status);
      timing = analysis_.view();
      detail::BalanceSelectionStats selected;
      if (auto status = detail::prepare_balance_candidates(g, timing, prefer_sharing,
            evaluator_.selected_, selection, selected, false, &balance_density_); !status)
        return backend_error(status);
      should_rebuild = selected.winners != 0;
      ranked_commit_.enabled = analysis_.ranked_revision_ == graph.revision_;
      ranked_commit_.has_pruned = false;
      ranked = &ranked_commit_;
    }

    if (should_rebuild) {
      const auto slot = free_slot();
      auto& next = graphs_[slot];
      AigView view;
      detail::CommitResult stats;
      const auto rebuild = [&] {
        return detail::commit_device(g, timing, selection, graph.depth(), max_depth,
            detail::DepthRetry::none, evaluator_.results_, scan_scratch_, next.storage_, view, stats,
            ranked, oversized ? &ordered : nullptr);
      };
      if (auto status = rebuild(); !status) return backend_error(status);
      if (oversized && prefer_sharing && stats.depth > max_depth) {
        ordered.prefer_sharing = false;
        // The first rebuild used the leaf segments of its wide trees as sort space.
        if (auto status = detail::collect_balance_leaves(g, ordered); !status)
          return backend_error(status);
        if (auto status = rebuild(); !status) return backend_error(status);
      }
      if (stats.unresolved || stats.depth > max_depth)
        return invalid("GPU balance could not commit within --max-depth");
      next.set_resident(view, stats.depth);
      if (stats.ranked) ranked_commit_.seed_revision = next.revision_;
      current = slot;
    }
  }

  if (auto status = evaluator_.release_pass(ands >= detail::kSparseCandidateAnds); !status)
    return backend_error(status);
  if (auto status = scan_scratch_.discard(); !status) return backend_error(status);
  published_ = current;
  const auto view = graphs_[current].view();
  return Snapshot{view.node_count - view.first_and, graphs_[current].depth()};
}

}  // namespace aig::gpu
