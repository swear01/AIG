// Merges the gates of a circuit that have the same function of the inputs, up to complement.
#pragma once

#include <cstdint>
#include <vector>

#include "aig/aig.hpp"
#include "cpu/stop.hpp"
#include "cpu/truth.hpp"

namespace aig::cpu {

// The gate reached first by level stays, and gates that no output needs any more go. Functions
// are compared by a 128-bit digest of their complete truth tables, so callers check the result
// against the function they need. At most kMaxInputs inputs. `work` grows by an estimate of the
// nanoseconds spent.
Aig sweep(const Aig& net, std::uint64_t& work, const Stop& stop = {});

// Gates that an output needs, by level or as they are numbered.
std::vector<NodeId> needed_gates(const Aig& net, bool by_level);

// For every listed gate, and all inputs, the literal of the first node with the same function up to
// complement; -1 for the others. `order` lists gates after their operands. Compares digests.
std::vector<int> twins(const Aig& net, const std::vector<NodeId>& order,
                       std::uint64_t& work, const Stop& stop = {});

// Complete truth tables of all outputs, one after the other; throws for more than kMaxInputs.
std::vector<std::uint64_t> outputs(const Aig& net);
// Whether the circuit computes these tables, by simulating every input.
bool computes(const Aig& net, const std::vector<std::uint64_t>& tables, std::uint64_t& work);

}  // namespace aig::cpu
