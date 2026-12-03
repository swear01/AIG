#pragma once

#include "aig/aig.hpp"

namespace aig {

class CpuExecutor;

// Balance positive AND trees, keeping shared and complemented edges as cuts.
Result<Aig> balance(const Aig& graph, std::uint32_t max_depth, bool prefer_sharing,
                    CpuExecutor& executor);

}  // namespace aig
