#pragma once

#include <cstdint>

namespace aig {

struct ResubSearchOptions {
  std::uint32_t max_leaves = 8;
  std::uint32_t max_new_nodes = 1;
  bool zero_gain = false;
  bool preserve_levels = false;
  // Fanout levels of observability don't-cares (ABC resub -F). Zero matches exactly.
  std::uint32_t odc_levels = 0;

  bool operator==(const ResubSearchOptions&) const = default;
};

}  // namespace aig
