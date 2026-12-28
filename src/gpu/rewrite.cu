#include "gpu/rewrite.hpp"

#include <algorithm>
#include <chrono>

#include "alap.cuh"
#include "commit.cuh"
#include "followup.cuh"
#include "fraig.cuh"
#include "sopbalance.cuh"
#include "hash.cuh"
#include "internal.cuh"
#include "aig/dont_care.hpp"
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
  total.followup_rounds += batch.followup_rounds;
  total.followup_committed += batch.followup_committed;
  total.followup_removed += batch.followup_removed;
  total.followup_restarts += batch.followup_restarts;
}

Snapshot snapshot(const DeviceAig& g) {
  return {g.view().node_count - g.view().first_and, g.depth()};
}

}  // namespace

void RewriteEngine::AlapDeleter::operator()(detail::AlapCuts* plan) const { delete plan; }
void RewriteEngine::FollowupDeleter::operator()(detail::Followup* rounds) const { delete rounds; }

Status RewriteEngine::follow_up(int& current, std::uint32_t base_nodes, std::uint32_t max_depth,
                                const unsigned* refactor_leaves, bool release_records,
                                RoundStats& stats, const ResubSearchOptions* resub_options) {
  if (!followup_) followup_.reset(new detail::Followup);
  auto& rounds = *followup_;
  bool restarted = false;
  for (bool again = true; again;) {
    again = false;
    auto& graph = graphs_[current];
    const auto g = graph.view();
    if (g.node_count == g.first_and) break;
    // A restart just completed both directions on the compacted graph.
    // A ranked commit already supplied a seed for analyze_current.
    AnalysisView timing;
    bool ranked = false;
    if (restarted || ranked_commit_.seed_revision == graph.revision_) {
      if (auto status = analyze_current(graph); !status) return status;
      timing = analysis_.view();
      ranked = analysis_.ranked();
    } else if (auto status = analysis_.start_resident(g, nullptr, ResidentLevels::measured,
                                                       nullptr, &timing, ranked); !status) {
      return status;
    }
    const auto levels = ranked ? ResidentLevels::ranked : ResidentLevels::measured;
    detail::HashView hash;
    const bool reuse_hash = evaluator_.hash_revision_ == graph.revision_;
    evaluator_.hash_revision_ = 0;
    if (auto status = detail::prepare_hash(g, evaluator_.hash_, hash, nullptr, reuse_hash); !status)
      return status;
    evaluator_.hash_revision_ = graph.revision_;
    // The graph is not published yet and its arrays belong to this slot. The first
    // attempt takes the slots the batch freed. A zero-gain batch frees next to none
    // while its rounds still add ANDs, so a sixteenth of the ANDs is always spare.
    // A guess that is too small evaluates every listed root again after a restart,
    // and the restart then takes all slots of the arrays.
    const auto slots = static_cast<std::uint32_t>(g.fanin1 - g.fanin0);
    auto capacity = slots;
    if (!restarted) {
      const auto spare = (g.node_count - g.first_and) / 16 + 1024;
      capacity = std::min(slots, std::max(base_nodes, g.node_count + spare));
      capacity = g.node_count + std::min(followup_spare_, capacity - g.node_count);
    }
    if (auto status = rounds.begin(const_cast<Lit*>(g.fanin0), const_cast<Lit*>(g.fanin1),
                                   const_cast<Lit*>(g.pos), g, capacity, timing,
                                   followup_info_.data(), hash,
                                   resub_options ? &evaluator_.claims_ : nullptr); !status) return status;
    // Rewrite rounds whose roots and candidates fit the buffers of earlier rounds are
    // enqueued in batches that read nothing back; each round stops the batch where the
    // host has to act. Refactor and resub rounds are evaluated by the host.
    const bool device_rounds = !refactor_leaves && !resub_options;
    CandidateEvaluator::FollowupCapacity device{};
    const auto frontier = [&] {
      return rounds.enqueue_frontier(device_rounds ? device.roots : ~0u, nullptr);
    };
    if (auto status = frontier(); !status) return status;
    if (auto status = rounds.sync(nullptr); !status) return status;
    // Each step reads the counters once. A step either ends the loop, commits a round, or
    // clears a stop by rebuilding the hash or the users index, after which the next round
    // goes on; no stop repeats without a commit in between.
    for (;;) {
      const auto stop = rounds.stopped();
      if (stop & detail::kStopRestart) {
        // Renumbering carries these roots forward and reserves the slots requested
        // by the selected records. If the graph stayed the same, the slots grow.
        again = restarted = true;
        break;
      }
      if (rounds.sweeping()) {
        if (auto status = rounds.finish_commit(nullptr); !status) return status;
        // Resub searches the batch's neighbourhood once, as ABC visits each node once.
        if (resub_options) break;
        // The round is complete; the frontier enqueued after it was skipped.
        if (!rounds.stopped()) {
          if (auto status = frontier(); !status) return status;
          if (auto status = rounds.sync(nullptr); !status) return status;
        }
        continue;
      }
      if (stop & detail::kStopDone) break;
      if ((stop & detail::kStopHost) && !rounds.host_evaluate()) {
        // The hash could fill up, or the users index was rebuilt: go on with the round.
        if (rounds.hash_full()) {
          if (auto status = rounds.make_room(nullptr); !status) return status;
        }
        if (auto status = rounds.resume(nullptr); !status) return status;
        if (auto status = frontier(); !status) return status;
        if (auto status = rounds.sync(nullptr); !status) return status;
        continue;
      }
      const auto in = rounds.input();
      if (device_rounds && !stop && device.roots && device.candidates) {
        // The device may commit without reporting the winners to the host.
        analysis_.revision_ = 0;
        evaluator_.hash_revision_ = 0;
        if (auto status = evaluator_.prepare_followup_device(in, device); !status) return status;
        // Each round that goes on commits a winner and removes more ANDs than it adds, so
        // the live ANDs bound the rounds. The host enqueues until it sees a stop; the
        // rounds it enqueued behind that stop do nothing.
        // The host stays one round ahead of the listing, which keeps the device busy
        // without enqueuing many rounds behind a stop.
        for (std::uint32_t k = 0; k < in.capacity; ++k) {
          if (auto status = rounds.wait_listed(1, nullptr); !status) return status;
          if (rounds.posted_stop()) break;
          if (auto status = evaluator_.rewrite_followup_device(in, hash, max_depth, device,
                                                               rounds.grid(), nullptr);
              !status) return status;
          const auto selected = evaluator_.selected_view();
          if (auto status = rounds.enqueue_carry_found(nullptr); !status) return status;
          if (auto status = rounds.enqueue_commit(selected.records, selected.count, in.capacity,
                                                  2, nullptr);
              !status) return status;
          if (auto status = frontier(); !status) return status;
        }
        if (auto status = rounds.sync(nullptr); !status) return status;
        continue;
      }
      if (auto status = rounds.resume(nullptr); !status) return status;
      std::uint32_t candidates = 0, winners = 0;
      if (auto status = evaluator_.run_followup(rounds.input(), hash, max_depth, refactor_leaves,
                                                candidates, winners, resub_options);
          !status) return status;
      // A search without winners leaves both tables valid for the next pass.
      if (!winners) break;
      analysis_.revision_ = 0;
      evaluator_.hash_revision_ = 0;
      if (device_rounds) device = evaluator_.followup_capacity();
      const auto selected = evaluator_.selected_view();
      if (auto status = rounds.enqueue_carry_found(nullptr); !status) return status;
      if (auto status = rounds.enqueue_commit(selected.records, selected.count,
                                              in.graph.node_count, 2, nullptr);
          !status) return status;
      if (auto status = rounds.sync(nullptr); !status) return status;
      if (rounds.stopped() & detail::kStopRestart) continue;
      if (rounds.sweeping()) {
        if (auto status = rounds.finish_commit(nullptr); !status) return status;
      }
      // Further resub rounds walk long chains one step at a time, and the chains they
      // leave keep later passes from cutting depth.
      if (resub_options) break;
      if (rounds.stopped()) continue;
      if (auto status = frontier(); !status) return status;
      if (auto status = rounds.sync(nullptr); !status) return status;
    }
    stats.followup_rounds += rounds.counts().rounds;
    stats.followup_committed += rounds.counts().committed;
    // The last round is kept even when it adds more ANDs than it removes.
    const auto& counts = rounds.counts();
    stats.followup_removed += counts.removed > counts.created ? counts.removed - counts.created : 0;
    stats.followup_restarts += again;
    if (!rounds.edited() && !again) {
      if (!timing.rev_level) {
        if (auto status = analysis_.finish_reverse(g, nullptr, ranked); !status) return status;
      }
      analysis_.publish(graph.revision_, ranked);
      break;
    }
    int slot = 0;
    while (slot == published_ || slot == current) ++slot;
    auto& spare = graphs_[slot];
    AigView view;
    const std::uint32_t* and_uses = nullptr;
    RankSeed seed;
    if (auto status = rounds.finish(scan_scratch_, spare.storage_, view,
                                    again ? &followup_info_ : nullptr, and_uses,
                                    seed.and_key); !status) return status;
    // The renumbered graph takes the place of the batch output. Every other pass
    // alternates between two slots, so the third one does not stay allocated.
    const auto bound = graph.depth();
    graph.storage_.swap(spare.storage_);
    if (auto status = spare.storage_.discard(); !status) return status;
    auto& next = graph;
    // Levels only fell, so the old depth bounds the new one until it is measured.
    next.set_resident(view, bound);
    if (auto status = analysis_.start_resident(view, nullptr, levels, ranked ? &seed : nullptr,
                                               nullptr, ranked, and_uses); !status) return status;
    analysis_.publish(next.revision_, ranked);
    if (auto status = detail::copy_and_wait(&next.depth_, analysis_.view().depth,
                                            sizeof(next.depth_), cudaMemcpyDeviceToHost, nullptr);
        !status) return status;
  }
  // The candidate buffers follow the rule of the first batch.
  if (auto status = evaluator_.release_pass(release_records); !status) return status;
  return {};
}

Status RewriteEngine::analyze_current(const DeviceAig& graph) {
  if (analysis_.revision_ == graph.revision_ && analysis_.view().node_count) return {};
  // A graph numbered by the ranked commit arrives with its levels.
  if (ranked_commit_.seed_revision == graph.revision_ && graph.revision_) {
    const RankSeed levels{ranked_commit_.seed.data(), true};
    return analyze_resident(graph, analysis_, nullptr, ResidentLevels::measured, &levels);
  }
  return analyze_resident(graph, analysis_);
}

bool RewriteEngine::recover_device_memory(const Error& error, int keep_slot) {
  const auto synchronized = cudaStreamSynchronize(nullptr);
  cudaGetLastError();
  analysis_.revision_ = 0;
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
  return discard_workspaces(keep_slot);
}

bool RewriteEngine::discard_workspaces(int keep_slot) {
  analysis_.revision_ = 0;
  evaluator_.hash_revision_ = 0;
  evaluator_.selected_view_ = {};
  analysis_.view_ = {};
  ranked_commit_.seed_revision = 0;
  ranked_commit_.has_pruned = false;
  cuts_.view_ = {};
  cuts_.revision_ = 0;
  for (auto* buffer : {&analysis_.storage_, &cuts_.storage_, &evaluator_.hash_,
                       &evaluator_.matches_, &evaluator_.results_, &evaluator_.claims_,
                       &evaluator_.selected_, &evaluator_.resub_scan_, &evaluator_.kernel_scratch_,
                       &followup_info_, &found_device_,
                       &scan_scratch_, &analysis_.rank_scratch_, &ranked_commit_.pruned,
                       &ranked_commit_.seed}) {
    if (auto status = buffer->discard(); !status) return false;
  }
  if (alap_) {
    if (auto status = alap_->discard(); !status) return false;
  }
  if (followup_) {
    if (auto status = followup_->discard(); !status) return false;
  }
  if (fraig_) {
    if (auto status = fraig_->discard(); !status) return false;
  }
  if (sop_balance_) {
    if (auto status = sop_balance_->discard_all(); !status) return false;
  }
  for (int slot = 0; slot < static_cast<int>(graphs_.size()); ++slot) {
    auto& graph = graphs_[slot];
    graph.and_by_level_ = nullptr;
    graph.device_level_begin_ = nullptr;
    graph.level_begin_.clear();
    if (auto status = graph.schedule_.discard(); !status) return false;
    if (auto status = graph.schedule_scan_.discard(); !status) return false;
    if (slot != published_ && slot != keep_slot) {
      graph.set_resident({}, 0);
      if (auto status = graph.storage_.discard(); !status) return false;
    }
  }

  // Kernel stacks and allocations outside the pool can only use what the pool gives back.
  if (detail::trim_pool() != cudaSuccess) return false;
  cudaGetLastError();
  return true;
}

void RewriteEngine::release_unused_memory() {
  detail::trim_pool();
  cudaGetLastError();
}

Result<Aig> RewriteEngine::download() const {
  if (published_ >= 0) {
    const auto& graph = graphs_[published_];
    return read_graph(graph);
  }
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
  return tracked([&] {
    return with_memory_retry([&]() {
      return rewrite_impl(input, max_depth, rounds, allow_zero_gain, profile, std::nullopt,
                          nullptr);
    });
  });
}

Result<Snapshot> RewriteEngine::refactor(const Aig* input, std::uint32_t max_depth,
                                          unsigned max_leaves, bool allow_zero_gain,
                                          unsigned dc_support) {
  if (max_leaves < kRefactorMinLeaves || max_leaves > kRefactorMaxLeaves)
    return invalid("refactor cut size is outside the supported range");
  if (dc_support != 0 &&
      (dc_support < dc_detail::kMinSupport || dc_support > dc_detail::kMaxSupport))
    return invalid("dcrefactor support size is outside the supported range");

  struct Support {
    unsigned& value;
    ~Support() { value = 0; }
  } support{evaluator_.refactor_dc_support_};
  support.value = dc_support;
  return tracked([&] {
    return with_memory_retry([&]() {
      return rewrite_impl(input, max_depth, 1, allow_zero_gain, nullptr, max_leaves);
    });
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
  auto result = tracked([&] {
    return with_memory_retry([&]() {
      return rewrite_impl(input, max_depth, 1, options.zero_gain, stats ? &profile : nullptr,
                          std::nullopt, &options);
    });
  });
  if (stats) *stats = profile.empty() ? RoundStats{} : profile.front();
  return result;
}

Result<Snapshot> RewriteEngine::rewrite_impl(const Aig* input, std::uint32_t max_depth,
                                            std::uint32_t rounds, bool allow_zero_gain,
                                            std::vector<RoundStats>* profile,
                                            std::optional<unsigned> refactor_leaves,
                                            const ResubSearchOptions* resub_options) {
  if (profile) profile->clear();
  int current = input ? -1 : published_;
  auto free_slot = [&] {
    for (int slot = 0; slot < static_cast<int>(graphs_.size()); ++slot) {
      if (slot != published_ && slot != current) return slot;
    }
    std::unreachable();
  };

  if (current < 0 && !input) return invalid("GPU rewrite has no snapshot");
  if (current >= 0 && max_depth < graphs_[current].depth())
    return invalid("max depth is below the current depth");

  // A single-round pass follows each accepted batch with rounds on the region it changed.
  const bool with_followups = rounds == 1;
  std::uint32_t round_start_ands = 0;
  RoundStats total;
  for (std::uint32_t round = 0; rounds == 0 || round < rounds;) {
    const auto start = Clock::now();
    RoundStats stats;
    const bool fresh = current < 0;
    if (fresh) {
      current = free_slot();
      if (auto uploaded = upload_input(*input, current); !uploaded)
        return std::unexpected(uploaded.error());
      stats.upload_ns = ns_since(start);
    }
    auto& graph = graphs_[current];
    if (resub_options && !fresh && graph.revision_ == empty_resub_.revision &&
        max_depth == empty_resub_.max_depth && *resub_options == empty_resub_.options) {
      if (profile) {
        stats.device_bytes = device_bytes();
        stats.total_ns = ns_since(start);
        profile->push_back(stats);
      }
      break;
    }
    auto phase = Clock::now();
    if (auto status = analyze_current(graph); !status) {
      if (fresh) drop_input(current);
      return backend_error(status);
    }
    if (fresh) {
      // The analysis is the first pass over the levels of an uploaded graph.
      if (auto admitted = admit_analyzed_input(current, max_depth); !admitted)
        return std::unexpected(admitted.error());
    }
    const auto previous = snapshot(graph);
    round_start_ands = previous.ands;
    if (profile) {
      if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU analysis"); !status)
        return backend_error(status);
      stats.analyze_ns = ns_since(phase);
      phase = Clock::now();
    }
    std::uint8_t* found = nullptr;
    if (with_followups) {
      const std::size_t nodes = graph.view().node_count;
      if (auto status = found_device_.reserve((nodes + 3) / 4); !status) return backend_error(status);
      found = reinterpret_cast<std::uint8_t*>(found_device_.data());
      if (auto status = detail::check(cudaMemsetAsync(found, 0, nodes), "clear candidate marks");
          !status) return backend_error(status);
    }
    if (resub_options) {
      if (auto status = evaluator_.run_resub_device(graph, analysis_, max_depth, *resub_options,
                                                    nullptr, found);
          !status) return backend_error(status);
    } else if (refactor_leaves) {
      if (auto status = evaluator_.run_refactor_device(graph, analysis_, max_depth,
              *refactor_leaves, allow_zero_gain, nullptr, nullptr, found); !status)
        return backend_error(status);
    } else {
      if (!alap_) alap_.reset(new detail::AlapCuts);
      auto& plan = *alap_;
      {
        if (auto status = prepare_schedule(graph, analysis_, nullptr, false); !status)
          return backend_error(status);
        detail::DeviceFill fill;
        if (auto status = detail::device_fill(fill); !status) return backend_error(status);
        bool layered = detail::use_layered_cuts(graph.level_begin_, allow_zero_gain,
                                                      fill.block_nodes());
        if (layered) {
          auto prepared = plan.prepare(graph.view(), analysis_.view(), graph.depth(), nullptr);
          if (!prepared) return std::unexpected(Error{ErrorCode::kUnsupported, prepared.error()});
          layered = *prepared;
        }
        // Every ranking pass recycles its cuts: a chunk at a time, never a table per node.
        if (!layered) {
          if (auto status = plan.discard(); !status) return backend_error(status);
          if (auto status = plan.prepare_independent(graph.view(), nullptr); !status)
            return backend_error(status);
        }
      }
      if (profile) {
        if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU cuts"); !status)
          return backend_error(status);
        stats.cuts_ns = ns_since(phase);
        phase = Clock::now();
      }
      if (auto status = evaluator_.run_impl(graph, analysis_, cuts_, max_depth, nullptr, nullptr,
                                            allow_zero_gain, nullptr, nullptr,
                                            &plan, found);
          !status) return backend_error(status);
    }
    if (profile) {
      if (auto status = detail::check(cudaStreamSynchronize(nullptr), "GPU evaluation and selection");
          !status) return backend_error(status);
      stats.eval_ns = ns_since(phase);
    }

    const auto record_batch = [&] {
      stats.device_bytes = device_bytes();
      stats.total_ns = ns_since(start);
      add_batch(total, stats);
    };
    const auto selected = evaluator_.selected_view();
    if (previous.ands && selected.count && !selected.records) {
      // Only wide resub sorts the fanout rows. With unordered rows, rebuilding a
      // bounded divisor list on the same graph can expose a different candidate.
      if (resub_options && resub_options->max_leaves > 8 && !selected.waves)
        empty_resub_ = {graph.revision_, max_depth, *resub_options};
      if (profile) {
        record_batch();
        profile->push_back(total);
      }
      // Nothing was selected, so no commit follows to return the tables of this pass.
      if (auto status = evaluator_.release_pass(false); !status) return backend_error(status);
      break;
    }

    const int next_slot = free_slot();
    auto& next = graphs_[next_slot];
    const auto commit_start = Clock::now();
    ranked_commit_.enabled = analysis_.ranked_revision_ == graph.revision_;
    AigView view;
    detail::CommitResult result;
    using detail::DepthRetry;
    const detail::FollowupInfo followup{with_followups ? &followup_info_ : nullptr, found};
    ranked_commit_.has_pruned = false;
    constexpr std::array retries{DepthRetry::none, DepthRetry::budget, DepthRetry::prune,
                                 DepthRetry::non_deepening};
    // Selection finished reading candidate records and owns its winners separately.
    auto& commit_scratch = evaluator_.results_;
    if (!refactor_leaves && !resub_options) {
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
      if (retry == DepthRetry::prune && !ranked_commit_.has_pruned) continue;
      stats.commit.depth_retries += retry != DepthRetry::none;
      stats.commit.depth_fallback = retry == DepthRetry::non_deepening;
      if (auto status = detail::commit_device(graph.view(), analysis_.view(),
              selected, previous.depth, max_depth, retry, commit_scratch,
              scan_scratch_, next.storage_, view, result, &ranked_commit_,
              nullptr, followup); !status)
        return backend_error(status);
      if (result.unresolved || result.depth <= max_depth) break;
    }
    if (auto status = evaluator_.release_pass(previous.ands >= detail::kSparseCandidateAnds);
        !status) return backend_error(status);

    if (result.unresolved) return invalid("GPU commit could not resolve replacement dependencies");
    if (result.depth > max_depth)
      return invalid("depth exceeds the bound after the non-deepening commit");
    const Snapshot summary{view.node_count - view.first_and, result.depth};
    stats.commit.committed = result.committed;
    stats.commit.dropped = result.dropped;
    stats.commit.depth_dropped = result.winners - result.committed - result.dropped;
    if (stats.commit.depth_fallback) stats.commit.depth_fallback_dropped = stats.commit.depth_dropped;
    stats.commit.gain_sum = result.gain;
    const bool accepted = result.winners && (!round || summary.ands <= previous.ands);
    if (accepted) {
      next.set_resident(view, result.depth);
      if (result.ranked) ranked_commit_.seed_revision = next.revision_;
      current = next_slot;
      if (result.has_info) {
        if (auto status = follow_up(current, graph.view().node_count, max_depth,
                                    refactor_leaves ? &*refactor_leaves : nullptr,
                                    previous.ands >= detail::kSparseCandidateAnds, stats,
                                    resub_options); !status) return backend_error(status);
      }
    }
    if (with_followups) {
      // Later passes run no rounds; they do not carry these buffers at their own peak.
      for (auto* buffer : {&followup_info_, &found_device_}) {
        if (auto status = buffer->discard(); !status) return backend_error(status);
      }
      if (followup_) {
        if (auto status = followup_->discard(); !status) return backend_error(status);
      }
    }
    if (profile) {
      if (!accepted) {
        stats.commit.committed = 0;
        stats.commit.gain_sum = 0;
      }
      stats.commit.total_ns = stats.commit.canon_ns = ns_since(commit_start);
      stats.candidates = result.candidates;
      stats.select.selected = result.winners;
      stats.select.rounds = result.candidates ? selected.waves : 0;
      record_batch();
    }
    if (profile) profile->push_back(total);
    if (snapshot(graphs_[current]).ands >= round_start_ands) break;
    total = {};
    ++round;
  }

  published_ = current;
  return snapshot(graphs_[current]);
}

}  // namespace aig::gpu
