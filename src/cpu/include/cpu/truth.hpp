// Layout shared by whole-circuit simulation and incremental gate updates.
#pragma once

#include <cstddef>
#include <cstdint>

namespace aig::cpu {

using Word = std::uint64_t;
inline constexpr std::uint32_t kMaxInputs = 20;
inline constexpr std::size_t kLeastSample = 16;

// Complete tables repeat shorter functions to fill the minimum sample.
std::size_t table_words(std::uint32_t inputs);

}  // namespace aig::cpu
