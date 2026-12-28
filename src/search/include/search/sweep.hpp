// Merges the gates of a circuit that have the same function of the inputs, up to complement.
#pragma once

#include <cstdint>
#include <vector>

#include "aig/aig.hpp"

namespace aig::search {

// The gate reached first by level stays. Functions are compared by a 128-bit digest of their
// complete truth tables, so callers check the result against the function they need. At most
// kMaxInputs inputs. `work` grows by an estimate of the nanoseconds spent.
Aig sweep(const Aig& net, std::uint64_t& work);

// Complete truth tables of all outputs, one after the other.
std::vector<std::uint64_t> outputs(const Aig& net);
// Whether the circuit computes these tables, by simulating every input.
bool computes(const Aig& net, const std::vector<std::uint64_t>& tables, std::uint64_t& work);

}  // namespace aig::search
