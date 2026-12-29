#pragma once

#include <cstdint>
#include <span>

#include "search/engine.hpp"

namespace aig::search {

// Estimated additional bytes after parsing. Pass these counts to
// run::Resources::workers to reserve half of current headroom for growth.
struct MemoryEstimate {
  std::uint64_t shared;
  std::uint64_t per_worker;
};

MemoryEstimate estimate_memory(std::span<const Aig> starts, const Settings& settings = {});

// Explicit thread counts determine the search trajectory. Never silently
// change them; refuse a request that exceeds the memory budget.
void check_memory(std::span<const Aig> starts, const Settings& settings, int threads, std::uint64_t available = 0);

}  // namespace aig::search
