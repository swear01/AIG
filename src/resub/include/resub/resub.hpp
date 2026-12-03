#pragma once

#include "aig/canon.hpp"
#include "analysis/cpu_executor.hpp"
#include "resub/search.hpp"
#include "rewrite/select.hpp"

namespace aig {

class ResubEngine {
 public:
  explicit ResubEngine(std::uint32_t threads = 1) : cpu_(threads) {}

  // Analyze, evaluate, select and commit one round on a canonical snapshot.
  Result<Aig> round(const Aig& graph, std::uint32_t max_depth,
                    const ResubSearchOptions& options = {});

 private:
  CpuExecutor cpu_;
  CpuLayers layers_;
  Analysis analysis_;
  std::vector<Candidate> candidates_;
  std::vector<std::uint32_t> winners_;
  Selector selector_;
  Canonicalizer canon_;
};

}  // namespace aig
