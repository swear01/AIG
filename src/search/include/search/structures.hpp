// Small circuits for all 222 classes of functions of four inputs, for Rewriter.
#pragma once

#include <cstdint>
#include <span>

#include "rwr/rwr.hpp"

namespace aig::search {

// Several ways to build the function of a class, the smallest and shallowest ones first. Made by
// tools/gen_structures with the search engine itself.
std::span<const rwr::Subgraph> structures(std::uint8_t cls) noexcept;

}  // namespace aig::search
