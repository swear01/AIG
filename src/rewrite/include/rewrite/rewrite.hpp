// One `rewrite` pass with bounded follow-up batches for affected roots.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <optional>
#include <vector>

#include "aig/aig.hpp"
#include "aig/canon.hpp"
#include "analysis/analysis.hpp"
#include "analysis/cpu_executor.hpp"
#include "eval/candidate.hpp"
#include "rewrite/affected.hpp"
#include "rewrite/commit.hpp"
#include "rewrite/select.hpp"

namespace aig {

struct RewriteStats {
  EvalStats eval;
  SelectStats select;
  CommitStats commit;
  std::uint32_t candidates = 0;
  std::uint64_t analyze_ns = 0, cuts_ns = 0, eval_ns = 0, select_ns = 0;
  std::uint64_t total_ns = 0;
};

// Reusable buffers across rounds.
class RewriteEngine {
 public:
  // Library callers opt in to parallelism. Zero selects the available CPUs.
  RewriteEngine() : cpu_(1) {}
  explicit RewriteEngine(std::uint32_t threads) : cpu_(threads) {}
  // `g` must be canonical (as produced by read_aiger or a previous round).
  // `max_depth` is the global bound D; D >= depth(g) is required.
  Result<Aig> round(const Aig& g, std::uint32_t max_depth, RewriteStats* stats = nullptr,
                     bool zero_gain = false);

 private:
  Result<Aig> batch(const Aig& g, std::uint32_t max_depth, RewriteStats* stats,
                    bool zero_gain, std::span<const std::uint8_t> active);

  AffectedRoots affected_;
  CpuExecutor cpu_;
  CpuLayers layers_;
  Analysis analysis_;
  CutSet cuts_;
  std::vector<std::uint8_t> cut_required_;
  std::vector<Candidate> cands_;
  std::vector<std::uint32_t> chosen_;
  Selector selector_;
  Canonicalizer canon_;
  struct NoCandidates {
    Aig graph;
    // Bounds for which evaluation found no candidates, indexed by gain mode.
    std::array<std::optional<std::uint32_t>, 2> bounds;
  } no_candidates_;
};

}  // namespace aig
