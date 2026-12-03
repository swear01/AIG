#include "gpu/rewrite.hpp"

#include <chrono>

#include "commit.cuh"
#include "internal.cuh"
#include "refactor/options.hpp"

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

Snapshot snapshot(const DeviceAig& g) {
  return {g.view().node_count - g.view().first_and, g.depth()};
}

}  // namespace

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
  auto result = rewrite_impl(input, max_depth, rounds, allow_zero_gain, profile);
  if (!result) cudaStreamSynchronize(nullptr);
  return result;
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
  const bool small_refactor = !min_gpu_ands_ &&
      (shape.ands < 2048 || (shape.ands < 4096 && shape.depth > 32));
  if (small || small_refactor) {
    std::optional<Aig> downloaded;
    if (!host) {
      auto result = download();
      if (!result) return std::unexpected(result.error());
      downloaded = std::move(*result);
      host = &*downloaded;
    }
    auto next = refactor_cpu_.round(*host, max_depth, max_leaves, allow_zero_gain);
    if (!next) return std::unexpected(next.error());
    if (downloaded && *next == *downloaded) return shape;
    host_depth_ = depth(*next);
    host_ = std::move(*next);
    published_ = -1;
    return Snapshot{host_->num_ands(), host_depth_};
  }

  auto result = rewrite_impl(input, max_depth, 1, allow_zero_gain, nullptr, max_leaves);
  if (!result) cudaStreamSynchronize(nullptr);
  return result;
}

Result<Snapshot> RewriteEngine::resub(const Aig* input, std::uint32_t max_depth,
                                     const ResubSearchOptions& options, RoundStats* stats) {
  if (options.max_leaves < 4 || options.max_leaves > 12 || options.max_new_nodes > 2) {
    if (stats) *stats = {};
    return std::unexpected(Error{ErrorCode::kUnsupported,
                                 "resub requires 4 <= K <= 12 and 0 <= N <= 2"});
  }
  std::vector<RoundStats> profile;
  auto result = rewrite_impl(input, max_depth, 1, options.zero_gain, stats ? &profile : nullptr,
                             std::nullopt, &options);
  if (stats) *stats = profile.empty() ? RoundStats{} : profile.front();
  if (!result) cudaStreamSynchronize(nullptr);
  return result;
}

Result<Snapshot> RewriteEngine::rewrite_impl(const Aig* input, std::uint32_t max_depth,
                                            std::uint32_t rounds, bool allow_zero_gain,
                                            std::vector<RoundStats>* profile,
                                            std::optional<unsigned> refactor_leaves,
                                            const ResubSearchOptions* resub_options) {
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
  // Small narrow cones underfill the GPU while waiting for dependent cuts.
  const auto width_limit = rounds == 1 && allow_zero_gain ? 24u : 16u;
  const bool narrow = !min_gpu_ands_ && ands < 4096 && old_depth >= 128 &&
                      old_depth < 1024 && ands <= width_limit * old_depth;
  const bool rewrite_cuts = !refactor_leaves && !resub_options;
  const bool independent_cuts = rewrite_cuts && narrow && ands >= kMinGpuAnds &&
                                rounds == 1 && !allow_zero_gain;
  const bool medium_rewrite = rounds == 1 && medium_cpu({ands, old_depth});
  const bool use_cpu = !refactor_leaves && (ands < min_gpu_ands ||
      (resub_options && resub_options->max_leaves > 8) ||
      (rewrite_cuts && ((narrow && !independent_cuts) || medium_rewrite)));
  std::optional<Aig> downloaded;
  if (use_cpu && current >= 0) {
    auto next = download();
    if (!next) return std::unexpected(next.error());
    downloaded = std::move(*next);
    host = &*downloaded;
    current = -1;
  }
  for (std::uint32_t round = 0; rounds == 0 || round < rounds; ++round) {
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
    auto phase = Clock::now();
    if (auto status = analyze_resident(graph, analysis_); !status) return backend_error(status);
    if (profile) {
      if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU analysis"); !status)
        return backend_error(status);
      stats.analyze_ns = ns_since(phase);
      phase = Clock::now();
    }
    const bool very_narrow = detail::narrow_deep(graph.view(), previous.depth,
                                                 detail::kVeryNarrowWidth);
    if (resub_options) {
      if (auto status = evaluator_.run_resub_device(graph, analysis_, max_depth, *resub_options);
          !status) return backend_error(status);
    } else if (refactor_leaves) {
      if (auto status = evaluator_.run_refactor_device(graph, analysis_, max_depth,
              *refactor_leaves, allow_zero_gain); !status) return backend_error(status);
    } else {
      constexpr std::uint32_t kMaxSeededAnds = 65536;
      const bool small_seeded = previous.ands >= 4096 && previous.ands < 8192 &&
          previous.depth >= 128 && previous.depth < 1024 && previous.ands < 32 * previous.depth;
      const bool medium_seeded = previous.ands >= 8192 && previous.ands < kMaxSeededAnds &&
          previous.depth >= 128 && previous.depth < 1024 && previous.ands < 80 * previous.depth;
      const bool deep_seeded = previous.ands < kMaxSeededAnds && !very_narrow &&
          detail::narrow_deep(graph.view(), previous.depth);
      auto seeds = independent_cuts ? CutSeedPeriod::one : CutSeedPeriod::none;
      if (allow_zero_gain && (deep_seeded || (rounds == 0 && small_seeded))) {
        seeds = CutSeedPeriod::four;
      } else if (allow_zero_gain && rounds == 0 && medium_seeded) {
        seeds = previous.depth >= 320 ? CutSeedPeriod::four : CutSeedPeriod::sixteen;
      } else if (!allow_zero_gain && rounds == 1 && small_seeded) {
        seeds = CutSeedPeriod::five;
      }
      // Very shallow graphs can use wide layers without paying many launches.
      const bool medium_narrow = !min_gpu_ands_ && previous.depth >= 128 &&
          previous.depth < 320 && previous.ands < previous.depth * 80;
      const bool layered = seeds == CutSeedPeriod::none && previous.depth < 1024 &&
          (previous.ands >= 8192 ||
           (previous.depth <= 32 && previous.ands >= kMinGpuAnds) ||
           (allow_zero_gain && previous.ands >= 4096 && medium_narrow));
      if (cut_revision_ != graph.revision_ || cut_seeds_ != seeds || cut_layered_ != layered) {
        cut_revision_ = 0;
        if (layered) {
          if (auto status = prepare_schedule(graph, analysis_); !status) return backend_error(status);
          if (auto status = enumerate_cuts(graph, analysis_, cuts_); !status) return backend_error(status);
        } else {
          if (auto status = enumerate_resident(graph, analysis_, cuts_, nullptr, seeds); !status)
            return backend_error(status);
        }
        cut_revision_ = graph.revision_;
        cut_seeds_ = seeds;
        cut_layered_ = layered;
      }
      if (profile) {
        if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU cuts"); !status)
          return backend_error(status);
        stats.cuts_ns = ns_since(phase);
        phase = Clock::now();
      }
      if (auto status = evaluator_.run_device(graph, analysis_, cuts_, max_depth, allow_zero_gain);
          !status) return backend_error(status);
    }
    if (profile) {
      if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU evaluation and selection");
          !status) return backend_error(status);
      stats.eval_ns = ns_since(phase);
    }

    const int next_slot = free_slot();
    auto& next = graphs_[next_slot];
    const auto commit_start = Clock::now();
    // For these medium shapes, the device DFS on a large unresolved component
    // can cost more than ordering the parallel commit on the host.
    const bool medium_component = previous.ands >= 16384 && previous.ands < 20480 &&
        previous.depth >= 128 && previous.depth < 320;
    const bool shallow_zero_gain = allow_zero_gain && previous.ands >= 32768 &&
        previous.ands < 65536 && previous.depth < 128;
    const bool parallel_commit = !min_gpu_ands_ && rewrite_cuts &&
        (medium_component || shallow_zero_gain);
    if (parallel_commit) {
      if (analysis_.host_revision_ != graph.revision_) {
        auto copy = read_graph(graph);
        if (!copy) return std::unexpected(copy.error());
        analysis_.host_graph_ = std::move(*copy);
        analysis_.host_revision_ = graph.revision_;
      }
      aig::analyze(analysis_.host_graph_, analysis_.host_analysis_);
    }
    host_commit_.graph = &analysis_.host_graph_;
    host_commit_.timing = &analysis_.host_analysis_;
    AigView view;
    detail::CommitResult result;
    using detail::DepthRetry;
    host_commit_.pruned.clear();
    host_commit_.rejected.clear();
    // On long chains, pruning every delaying root can discard most of the gain.
    const auto retries = very_narrow
        ? std::array{DepthRetry::none, DepthRetry::budget, DepthRetry::prune,
                     DepthRetry::non_deepening}
        : std::array{DepthRetry::none, DepthRetry::prune, DepthRetry::budget,
                     DepthRetry::non_deepening};
    for (const auto retry : retries) {
      if (retry == DepthRetry::prune && host_commit_.pruned.empty()) continue;
      stats.commit.depth_retries += retry != DepthRetry::none;
      stats.commit.depth_fallback = retry == DepthRetry::non_deepening;
      if (auto status = detail::commit_device(graph.view(), analysis_.view(),
              evaluator_.selected_view(), previous.depth, max_depth, retry, commit_scratch_,
              scan_scratch_, next.storage_, view, result, &host_commit_, parallel_commit); !status)
        return backend_error(status);
      if (result.unresolved || result.depth <= max_depth) break;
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
    if (result.winners && (!round || summary.ands <= previous.ands)) {
      next.set_resident(view, result.depth);
      if (host_commit_.has_ordered) {
        std::swap(analysis_.host_graph_, host_commit_.ordered);
        analysis_.host_revision_ = next.revision_;
      }
      current = next_slot;
    }
    if (profile) {
      stats.commit.total_ns = stats.commit.canon_ns = ns_since(commit_start);
      stats.candidates = result.candidates;
      stats.select.selected = result.winners;
      stats.select.rounds = result.candidates ? kSelectionWaves : 0;
      stats.device_bytes = analysis_.bytes() + cuts_.bytes() + evaluator_.bytes() +
                           commit_scratch_.bytes() + scan_scratch_.bytes() + balance_scratch_.bytes();
      for (const auto& slot : graphs_) stats.device_bytes += slot.bytes();
      stats.total_ns = ns_since(start);
      profile->push_back(stats);
    }
    if (summary.ands >= previous.ands) break;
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
