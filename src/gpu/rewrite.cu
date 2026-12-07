#include "gpu/rewrite.hpp"

#include <algorithm>
#include <chrono>
#include <numeric>

#include "commit.cuh"
#include "internal.cuh"

namespace aig::gpu {
namespace {

using Clock = std::chrono::steady_clock;

std::uint64_t ns_since(Clock::time_point t) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
}

std::unexpected<Error> backend_error(const Status& status) {
  return std::unexpected(Error{ErrorCode::kUnsupported, status.error()});
}

std::unexpected<Error> invalid(std::string message) {
  return std::unexpected(Error{ErrorCode::kInvalidGraph, std::move(message)});
}

Result<Aig> read_graph(const DeviceAig& graph) {
  const auto view = graph.view();
  Aig out;
  out.num_pis = view.first_and - 1;
  out.fanin0.resize(view.node_count);
  out.fanin1.resize(view.node_count);
  out.pos.resize(view.po_count);
  auto copy = [](std::vector<Lit>& dst, const Lit* src) {
    if (dst.empty()) return Status{};
    return detail::check(cudaMemcpyAsync(dst.data(), src, dst.size() * sizeof(Lit),
                                         cudaMemcpyDeviceToHost, nullptr), "read GPU graph");
  };
  for (auto [dst, src] : {std::pair{&out.fanin0, view.fanin0},
                          {&out.fanin1, view.fanin1}, {&out.pos, view.pos}}) {
    if (auto status = copy(*dst, src); !status) {
      cudaStreamSynchronize(nullptr);
      return backend_error(status);
    }
  }
  if (auto status = detail::check(cudaStreamSynchronize(nullptr), "read GPU graph"); !status)
    return backend_error(status);
  return out;
}

std::size_t mask_words(std::size_t nodes) {
  return (nodes + sizeof(std::uint32_t) - 1) / sizeof(std::uint32_t);
}

void add_batch(RoundStats& total, const RoundStats& batch) {
  total.select += batch.select;
  total.commit += batch.commit;
  total.candidates += batch.candidates;
  total.upload_ns += batch.upload_ns;
  total.analyze_ns += batch.analyze_ns;
  total.cuts_ns += batch.cuts_ns;
  total.eval_ns += batch.eval_ns;
  total.select_ns += batch.select_ns;
  total.total_ns += batch.total_ns;
  total.device_bytes = batch.device_bytes;
}

bool use_layered_cuts(std::span<const std::uint32_t> offsets) {
  constexpr std::uint32_t kMaxCutBatches = 1024;
  std::uint32_t batches = 0;
  std::uint32_t narrow_run = 0;
  for (std::size_t i = 1; i < offsets.size(); ++i) {
    const auto width = offsets[i] - offsets[i - 1];
    if (width >= detail::kCutWarpWidth) {
      ++batches;
      narrow_run = 0;
    } else {
      batches += narrow_run == 0;
      ++narrow_run;
      // One block would perform this entire run of dependent cut merges.
      if (narrow_run >= detail::kMaxNarrowLevels) return false;
    }
    if (batches >= kMaxCutBatches) return false;
  }
  // Batches with little independent work spend most of their time dispatching.
  constexpr auto kMinCutsPerBatch = 4 * detail::kBlockSize;
  return offsets.empty() || offsets.back() >= std::uint64_t{batches} * kMinCutsPerBatch;
}

Snapshot snapshot(const DeviceAig& g) {
  return {g.view().node_count - g.view().first_and, g.depth()};
}

}  // namespace

Status RewriteEngine::analyze_current(const DeviceAig& graph) {
  if (analysis_.revision_ == graph.revision_ && analysis_.view().node_count) return {};
  return analyze_resident(graph, analysis_);
}

bool RewriteEngine::recover_device_memory(const Error& error) {
  const auto synchronized = cudaStreamSynchronize(nullptr);
  cudaGetLastError();
  analysis_.revision_ = 0;
  cut_revision_ = 0;
  evaluator_.hash_revision_ = 0;
  evaluator_.selected_view_ = {};
  const auto separator = error.message.rfind(": ");
  if (synchronized != cudaSuccess || error.code != ErrorCode::kUnsupported ||
      separator == std::string::npos ||
      error.message.compare(separator + 2, std::string::npos,
                            cudaGetErrorString(cudaErrorMemoryAllocation)) != 0)
    return false;

  // All in-flight users have finished. The last published graph can still
  // be downloaded or used to replay the pass after discarding scratch.
  analysis_.view_ = {};
  cuts_.view_ = {};
  cuts_.revision_ = 0;
  for (auto* buffer : {&analysis_.storage_, &cuts_.storage_, &evaluator_.hash_,
                       &evaluator_.matches_, &evaluator_.results_, &evaluator_.claims_,
                       &evaluator_.selected_, &evaluator_.resub_fanouts_,
                       &evaluator_.resub_scan_, &frontier_device_, &commit_scratch_,
                       &scan_scratch_}) {
    if (auto status = buffer->discard(); !status) return false;
  }
  for (int slot = 0; slot < static_cast<int>(graphs_.size()); ++slot) {
    auto& graph = graphs_[slot];
    graph.and_by_level_ = nullptr;
    graph.device_level_begin_ = nullptr;
    graph.level_begin_.clear();
    if (auto status = graph.schedule_.discard(); !status) return false;
    if (auto status = graph.schedule_scan_.discard(); !status) return false;
    if (slot != published_) {
      graph.set_resident({}, 0);
      if (auto status = graph.storage_.discard(); !status) return false;
    }
  }

  if (cudaStreamSynchronize(nullptr) != cudaSuccess) return false;
  cudaGetLastError();
  return true;
}

Result<const Aig*> RewriteEngine::download_current() {
  const auto& graph = graphs_[published_];
  if (analysis_.host_revision_ != graph.revision_) {
    auto host = read_graph(graph);
    if (!host) return std::unexpected(host.error());
    analysis_.host_graph_ = std::move(*host);
    analysis_.host_revision_ = graph.revision_;
  }
  return &analysis_.host_graph_;
}

Result<Aig> RewriteEngine::download() const {
  if (published_ >= 0) {
    const auto& graph = graphs_[published_];
    if (analysis_.host_revision_ == graph.revision_) return analysis_.host_graph_;
    return read_graph(graph);
  }
  if (host_) return *host_;
  return invalid("GPU rewrite has no snapshot");
}

Result<Aig> RewriteEngine::round(const Aig& g, std::uint32_t max_depth, RoundStats* stats,
                                 bool allow_zero_gain) {
  // The original one-round API accepted a topological, noncanonical AIG.
  // CLI callers already provide a canonical snapshot through rewrite().
  const Aig* input = &g;
  std::optional<Aig> normalized;
  if (auto canonical = check_canonical(g); !canonical) {
    if (stats) *stats = {};
    if (auto valid = check_topological(g); !valid) return std::unexpected(valid.error());
    if (max_depth < depth(g)) return invalid("max depth is below the current depth");
    auto result = canonicalize(g);
    if (!result) return std::unexpected(result.error());
    normalized.emplace(std::move(*result));
    input = &*normalized;
  }
  std::vector<RoundStats> profile;
  auto result = rewrite(input, max_depth, 1, allow_zero_gain, stats ? &profile : nullptr);
  if (stats) *stats = profile.empty() ? RoundStats{} : profile.front();
  if (!result) return std::unexpected(result.error());
  return download();
}

Result<Snapshot> RewriteEngine::rewrite(const Aig* input, std::uint32_t max_depth,
                                       std::uint32_t rounds, bool allow_zero_gain,
                                       std::vector<RoundStats>* profile) {
  return with_memory_fallback([&](bool force_cpu) {
    return rewrite_impl(input, max_depth, rounds, allow_zero_gain, profile,
                        std::nullopt, nullptr, force_cpu);
  });
}

Result<Snapshot> RewriteEngine::refactor(const Aig* input, std::uint32_t max_depth,
                                          unsigned max_leaves, bool allow_zero_gain) {
  if (max_leaves < kRefactorMinLeaves || max_leaves > kRefactorMaxLeaves)
    return invalid("refactor cut size is outside the supported range");

  const int current = input ? -1 : published_;
  const Aig* host = input ? input : (host_ ? &*host_ : nullptr);
  if (current < 0 && !host) return invalid("GPU refactor has no snapshot");
  if (input) {
    if (auto valid = check_topological(*input); !valid) return std::unexpected(valid.error());
  }
  const auto shape = current >= 0 ? snapshot(graphs_[current])
      : Snapshot{host->num_ands(), input ? depth(*input) : host_depth_};
  const bool small = shape.ands < min_gpu_ands_.value_or(kMinGpuAnds);
  const auto on_cpu = [&]() -> Result<Snapshot> {
    if (!host) {
      auto snapshot = download_current();
      if (!snapshot) return std::unexpected(snapshot.error());
      host = *snapshot;
    }
    auto next = refactor_cpu_.round(*host, max_depth, max_leaves, allow_zero_gain);
    if (!next) return std::unexpected(next.error());
    if (current >= 0 && *next == *host) return shape;
    host_depth_ = depth(*next);
    host_ = std::move(*next);
    published_ = -1;
    return Snapshot{host_->num_ands(), host_depth_};
  };
  if (small) return on_cpu();

  return with_memory_fallback([&](bool force_cpu) {
    if (force_cpu) return on_cpu();
    return rewrite_impl(input, max_depth, 1, allow_zero_gain, nullptr, max_leaves);
  });
}

Result<Snapshot> RewriteEngine::resub(const Aig* input, std::uint32_t max_depth,
                                     const ResubSearchOptions& options, RoundStats* stats) {
  if (options.max_leaves < 4 || options.max_leaves > 12 || options.max_new_nodes > 2) {
    if (stats) *stats = {};
    return std::unexpected(Error{ErrorCode::kUnsupported,
                                 "resub requires 4 <= K <= 12 and 0 <= N <= 2"});
  }
  std::vector<RoundStats> profile;
  auto result = with_memory_fallback([&](bool force_cpu) {
    return rewrite_impl(input, max_depth, 1, options.zero_gain, stats ? &profile : nullptr,
                        std::nullopt, &options, force_cpu);
  });
  if (stats) *stats = profile.empty() ? RoundStats{} : profile.front();
  return result;
}

Result<Snapshot> RewriteEngine::rewrite_impl(const Aig* input, std::uint32_t max_depth,
                                            std::uint32_t rounds, bool allow_zero_gain,
                                            std::vector<RoundStats>* profile,
                                            std::optional<unsigned> refactor_leaves,
                                            const ResubSearchOptions* resub_options,
                                            bool force_cpu) {
  if (profile) profile->clear();
  int current = input ? -1 : published_;
  const Aig* host = input ? input : (host_ ? &*host_ : nullptr);
  std::optional<Aig> work;
  auto free_slot = [&] {
    for (int slot = 0; slot < static_cast<int>(graphs_.size()); ++slot) {
      if (slot != published_ && slot != current) return slot;
    }
    std::unreachable();
  };

  std::uint32_t old_depth;
  if (current >= 0) {
    old_depth = graphs_[current].depth();
  } else {
    if (!host) return invalid("GPU rewrite has no snapshot");
    if (input) {
      if (auto valid = check_topological(*input); !valid) return std::unexpected(valid.error());
      old_depth = depth(*input);
    } else {
      old_depth = host_depth_;
    }
  }
  if (max_depth < old_depth) return invalid("max depth is below the current depth");

  const auto min_gpu_ands = min_gpu_ands_.value_or(kMinGpuAnds);
  const auto ands = current >= 0 ? snapshot(graphs_[current]).ands : host->num_ands();
  const bool rewrite_cuts = !refactor_leaves && !resub_options;
  const bool use_cpu = !refactor_leaves && (force_cpu || ands < min_gpu_ands ||
      (resub_options && resub_options->max_leaves > 8));
  const Aig* downloaded = nullptr;
  if (use_cpu && current >= 0) {
    auto snapshot = download_current();
    if (!snapshot) return std::unexpected(snapshot.error());
    downloaded = host = *snapshot;
    current = -1;
  }
  const bool revisit_on_device = rounds == 1 && !allow_zero_gain && ands >= 262144 &&
      ((refactor_leaves && old_depth <= 32) ||
       (rewrite_cuts && old_depth >= 320 && old_depth < 1024));
  unsigned batch = 0;
  std::uint32_t round_start_ands = ands;
  bool device_active = false;
  RoundStats total;
  for (std::uint32_t round = 0; rounds == 0 || round < rounds;) {
    const auto start = Clock::now();
    RoundStats stats;
    if (use_cpu) {
      RewriteStats c;
      auto next = resub_options ? cpu_resub_.round(*host, max_depth, *resub_options)
                               : cpu_.round(*host, max_depth, profile ? &c : nullptr, allow_zero_gain);
      if (!next) return std::unexpected(next.error());
      if (profile) {
        stats.select = c.select;
        stats.commit = c.commit;
        stats.candidates = c.candidates;
        stats.analyze_ns = c.analyze_ns;
        stats.cuts_ns = c.cuts_ns;
        stats.eval_ns = c.eval_ns;
        stats.select_ns = c.select_ns;
        stats.total_ns = ns_since(start);
        profile->push_back(stats);
      }
      if (round && next->num_ands() > host->num_ands()) break;
      const bool progress = next->num_ands() < host->num_ands();
      work = std::move(*next);
      host = &*work;
      if (!progress) break;
      ++round;
      continue;
    }

    if (current < 0) {
      current = free_slot();
      if (auto status = upload_resident(*host, graphs_[current]); !status)
        return backend_error(status);
      stats.upload_ns = ns_since(start);
    }
    auto& graph = graphs_[current];
    const auto previous = snapshot(graph);
    if (batch == 0) round_start_ands = previous.ands;
    auto phase = Clock::now();
    if (auto status = analyze_current(graph); !status) return backend_error(status);
    if (profile) {
      if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU analysis"); !status)
        return backend_error(status);
      stats.analyze_ns = ns_since(phase);
      phase = Clock::now();
    }
    const auto* roots = device_active
        ? reinterpret_cast<const std::uint8_t*>(frontier_device_.data()) : nullptr;
    if (resub_options) {
      if (auto status = evaluator_.run_resub_device(graph, analysis_, max_depth, *resub_options);
          !status) return backend_error(status);
    } else if (refactor_leaves) {
      if (auto status = evaluator_.run_refactor_device(graph, analysis_, max_depth,
              *refactor_leaves, allow_zero_gain, nullptr, roots); !status) return backend_error(status);
    } else {
      if (roots || cut_revision_ != graph.revision_) {
        cut_revision_ = 0;
        bool layered = false;
        if (!roots) {
          if (detail::narrow_deep(graph.view(), graph.depth())) {
            // Resident analysis already has these levels on the host.
            std::vector<std::uint32_t> offsets(std::size_t{graph.depth()} + 1);
            const auto& level = analysis_.host_analysis_.level;
            for (NodeId id = graph.view().first_and; id < graph.view().node_count; ++id)
              ++offsets[level[id]];
            std::inclusive_scan(offsets.begin(), offsets.end(), offsets.begin());
            layered = use_layered_cuts(offsets);
          } else {
            if (auto status = prepare_schedule(graph, analysis_); !status) return backend_error(status);
            layered = use_layered_cuts(graph.level_begin_);
          }
        }
        if (layered) {
          if (auto status = prepare_schedule(graph, analysis_); !status) return backend_error(status);
          if (auto status = enumerate_cuts(graph, analysis_, cuts_); !status) return backend_error(status);
        } else {
          if (auto status = enumerate_resident(graph, analysis_, cuts_, nullptr,
                                              CutSeedPeriod::one, roots); !status)
            return backend_error(status);
        }
        cut_revision_ = roots ? 0 : graph.revision_;
      }
      if (profile) {
        if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU cuts"); !status)
          return backend_error(status);
        stats.cuts_ns = ns_since(phase);
        phase = Clock::now();
      }
      if (auto status = evaluator_.run_device(graph, analysis_, cuts_, max_depth,
                                               allow_zero_gain, nullptr, roots);
          !status) return backend_error(status);
    }
    if (profile) {
      if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU evaluation and selection");
          !status) return backend_error(status);
      stats.eval_ns = ns_since(phase);
    }

    const auto record_batch = [&] {
      stats.device_bytes = analysis_.bytes() + cuts_.bytes() + evaluator_.bytes() +
                           frontier_device_.bytes() + commit_scratch_.bytes() + scan_scratch_.bytes();
      for (const auto& slot : graphs_) stats.device_bytes += slot.bytes();
      stats.total_ns = ns_since(start);
      add_batch(total, stats);
    };
    const auto selected = evaluator_.selected_view();
    if (previous.ands && selected.count && !selected.records) {
      if (profile) {
        record_batch();
        profile->push_back(total);
      }
      device_active = false;
      if (previous.ands >= round_start_ands) break;
      total = {};
      batch = 0;
      ++round;
      continue;
    }

    const int next_slot = free_slot();
    auto& next = graphs_[next_slot];
    const auto commit_start = Clock::now();
    host_commit_.graph = &analysis_.host_graph_;
    host_commit_.timing = &analysis_.host_analysis_;
    AigView view;
    detail::CommitResult result;
    using detail::DepthRetry;
    std::uint8_t* followup = nullptr;
    if (revisit_on_device && batch == 0) {
      if (auto status = frontier_device_.reserve(mask_words(graph.view().node_count)); !status)
        return backend_error(status);
      followup = reinterpret_cast<std::uint8_t*>(frontier_device_.data());
    }
    host_commit_.pruned.clear();
    host_commit_.rejected.clear();
    constexpr std::array retries{DepthRetry::none, DepthRetry::budget, DepthRetry::prune,
                                 DepthRetry::non_deepening};
    // Selection finished reading candidate records and owns its winners separately.
    auto& commit_scratch =
        previous.ands >= detail::kSparseCandidateAnds ? evaluator_.results_ : commit_scratch_;
    if (previous.ands >= detail::kSparseCandidateAnds && !refactor_leaves && !resub_options) {
      // Commit does not read the cut table. The rebuild kernel was launched on the
      // null stream and still reads the table. cudaFree of an ordinary allocation
      // is only documented to possibly synchronize, so wait before releasing it.
      if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU rewrite cuts");
          !status) return backend_error(status);
      cuts_.view_ = {};
      cuts_.revision_ = 0;
      if (auto status = cuts_.storage_.discard(); !status) return backend_error(status);
    }
    for (const auto retry : retries) {
      if (retry == DepthRetry::prune && host_commit_.pruned.empty()) continue;
      stats.commit.depth_retries += retry != DepthRetry::none;
      stats.commit.depth_fallback = retry == DepthRetry::non_deepening;
      if (auto status = detail::commit_device(graph.view(), analysis_.view(),
              selected, previous.depth, max_depth, retry, commit_scratch,
              scan_scratch_, next.storage_, view, result, &host_commit_,
              false, nullptr, followup); !status)
        return backend_error(status);
      if (result.unresolved || result.depth <= max_depth) break;
    }
    if (previous.ands >= detail::kSparseCandidateAnds) {
      if (auto status = evaluator_.release_pass(); !status) return backend_error(status);
    }

    if (result.unresolved) return invalid("GPU commit could not resolve replacement dependencies");
    if (result.depth > max_depth)
      return invalid("depth exceeds the bound after the non-deepening commit");
    const Snapshot summary{view.node_count - view.first_and, result.depth};
    stats.commit.committed = result.committed;
    stats.commit.dropped = result.dropped;
    stats.commit.depth_dropped = result.winners - result.committed - result.dropped;
    if (stats.commit.depth_fallback) stats.commit.depth_fallback_dropped = stats.commit.depth_dropped;
    stats.commit.gain_sum = result.gain;
    const bool shrank = summary.ands < previous.ands;
    const bool accepted = result.winners &&
                         (batch == 0 ? (!round || summary.ands <= previous.ands) : shrank);
    device_active = accepted && result.has_frontier;
    if (accepted) {
      next.set_resident(view, result.depth);
      if (host_commit_.has_ordered) {
        std::swap(analysis_.host_graph_, host_commit_.ordered);
        analysis_.host_revision_ = next.revision_;
      }
      current = next_slot;
    }
    if (profile) {
      if (!accepted) {
        stats.commit.committed = 0;
        stats.commit.gain_sum = 0;
      }
      stats.commit.total_ns = stats.commit.canon_ns = ns_since(commit_start);
      stats.candidates = result.candidates;
      stats.select.selected = result.winners;
      stats.select.rounds = result.candidates ? kSelectionWaves : 0;
      record_batch();
    }
    if (device_active) {
      ++batch;
      continue;
    }
    if (profile) profile->push_back(total);
    if (snapshot(graphs_[current]).ands >= round_start_ands) break;
    total = {};
    batch = 0;
    ++round;
  }

  if (downloaded && work && *work == *downloaded) return snapshot(graphs_[published_]);
  if (current >= 0) {
    published_ = current;
    host_.reset();
    return snapshot(graphs_[current]);
  }
  if (work) host_ = std::move(work);
  published_ = -1;
  host_depth_ = depth(*host_);
  return Snapshot{host_->num_ands(), host_depth_};
}

}  // namespace aig::gpu
