// Rebuilds every conjunction of a circuit as a tree that joins its earliest operands first.
#pragma once

#include <cstdint>

#include "aig/aig.hpp"

namespace aig::search {

// A gate that has one user and is not inverted there belongs to the conjunction of that user, so
// the number of gates never grows, and no output gets later. Operands of the same level join where
// that gate exists already. `work` grows by an estimate of the nanoseconds spent.
Aig balance(const Aig& net, std::uint64_t& work);

}  // namespace aig::search
