#include "gpu/rewrite.hpp"

#include <chrono>
#include <numeric>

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

}  // namespace

Result<Aig> RewriteEngine::round(const Aig& g, std::uint32_t max_depth, RoundStats* stats,
                                bool allow_zero_gain) {
  if (stats) *stats = {};
  if (g.num_ands() < min_gpu_ands_) {
    if (auto valid = check_topological(g); !valid) return std::unexpected(valid.error());
    if (!small_graph_) small_graph_.emplace(cpu_.threads());
    RewriteStats c;
    auto result = small_graph_->round(g, max_depth, &c, allow_zero_gain);
    if (stats) {
      stats->select = c.select;
      stats->commit = c.commit;
      stats->candidates = c.candidates;
      stats->analyze_ns = c.analyze_ns;
      stats->cuts_ns = c.cuts_ns;
      stats->eval_ns = c.eval_ns;
      stats->select_ns = c.select_ns;
      stats->total_ns = c.total_ns;
    }
    return result;
  }

  const auto start = Clock::now();
  auto t = start;
  if (auto status = upload(g, graph_); !status) return backend_error(status);
  if (stats) stats->upload_ns = ns_since(t);
  if (max_depth < graph_.depth()) {
    return std::unexpected(Error{ErrorCode::kInvalidGraph, "max depth is below the current depth"});
  }

  t = Clock::now();
  const bool use_host_cuts = graph_.prefer_host_cuts();
  if (use_host_cuts) {
    aig::analyze(g, host_analysis_, cpu_, host_layers_);
    if (auto status = upload_analysis(graph_, host_analysis_, analysis_); !status)
      return backend_error(status);
  } else if (auto status = analyze(graph_, analysis_); !status) {
    return backend_error(status);
  }
  if (stats) {
    if (!use_host_cuts) {
      if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU analysis"); !status)
        return backend_error(status);
    }
    stats->analyze_ns = ns_since(t);
  }
  t = Clock::now();
  if (use_host_cuts) {
    aig::enumerate_cuts(g, host_analysis_, host_cuts_, cpu_, host_layers_);
    if (auto status = upload_cuts(graph_, host_cuts_, cuts_); !status) return backend_error(status);
  } else if (auto status = enumerate_cuts(graph_, analysis_, cuts_); !status) {
    return backend_error(status);
  }
  if (stats) {
    if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU cut enumeration"); !status)
      return backend_error(status);
    stats->cuts_ns = ns_since(t);
  }
  t = Clock::now();
  SelectionStats selection;
  if (auto status = evaluator_.run_selected(graph_, analysis_, cuts_, max_depth, candidates_,
                                            selection, allow_zero_gain);
      !status) return backend_error(status);
  if (stats) {
    stats->eval_ns = ns_since(t) - selection.time_ns;
    stats->select_ns = selection.time_ns;
    stats->candidates = selection.candidates;
    stats->select.rounds = selection.rounds;
    stats->select.selected = candidates_.size();
    stats->device_bytes = graph_.bytes() + analysis_.bytes() + cuts_.bytes() + evaluator_.bytes();
  }

  chosen_.resize(candidates_.size());
  std::iota(chosen_.begin(), chosen_.end(), 0u);
  ReadSnapshotLevels read_levels;
  if (!use_host_cuts) {
    read_levels = [this, n = g.num_nodes()]() -> Result<SnapshotLevels> {
      const auto device = analysis_.view();
      const auto copy_levels = [n](std::vector<std::uint32_t>& host, const std::uint32_t* src) {
        host.resize(n);
        return detail::copy_and_wait(host.data(), src, host.size() * sizeof(host[0]),
                                     cudaMemcpyDeviceToHost, nullptr);
      };
      if (auto status = copy_levels(host_analysis_.level, device.level); !status)
        return backend_error(status);
      if (auto status = copy_levels(host_analysis_.rev_level, device.rev_level); !status)
        return backend_error(status);
      return SnapshotLevels{host_analysis_.level, host_analysis_.rev_level};
    };
  }
  auto result = commit(canon_, g, candidates_, chosen_, host_analysis_.level, max_depth,
                       stats ? &stats->commit : nullptr, host_analysis_.rev_level, read_levels);
  if (stats) stats->total_ns = ns_since(start);
  return result;
}

}  // namespace aig::gpu
