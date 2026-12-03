#pragma once

#include <cstdint>

namespace aig {

struct ResubSearchOptions {
  std::uint32_t max_leaves = 8;
  std::uint32_t max_new_nodes = 1;
  bool zero_gain = false;
  bool preserve_levels = false;
};

}  // namespace aig
