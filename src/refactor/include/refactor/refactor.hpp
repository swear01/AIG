#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "aig/aig.hpp"
#include "aig/canon.hpp"
#include "analysis/analysis.hpp"
#include "analysis/cpu_executor.hpp"
#include "eval/struct_hash.hpp"
#include "refactor/options.hpp"
#include "rewrite/affected.hpp"
#include "rewrite/select.hpp"

namespace aig {

class RefactorEngine {
 public:
  explicit RefactorEngine(std::uint32_t threads = 1) : cpu_(threads) {}

  // The snapshot must be canonical. max_depth is the resolved global bound.
  Result<Aig> round(const Aig& g, std::uint32_t max_depth,
                    unsigned max_leaves = kRefactorDefaultLeaves, bool zero_gain = false);

 private:
  Result<Aig> batch(const Aig& g, std::uint32_t max_depth, unsigned max_leaves,
                    bool zero_gain, std::span<const std::uint8_t> active);

  AffectedRoots affected_;
  CpuExecutor cpu_;
  CpuLayers layers_;
  Analysis analysis_;
  StructHash hash_;
  Selector selector_;
  Canonicalizer canon_;
  std::vector<Candidate> candidates_;
  std::vector<std::uint32_t> chosen_;
  struct NoCandidates {
    Aig graph;
    std::uint32_t max_depth;
    unsigned max_leaves;
  };
  std::array<std::optional<NoCandidates>, 2> no_candidates_;
};

}  // namespace aig
