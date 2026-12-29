// Rebuilds the conjunctions of a circuit as trees that join their earliest operands first.
#pragma once

#include <cstdint>
#include <random>

#include "aig/aig.hpp"
#include "cpu/stop.hpp"

namespace aig::cpu {

// No gate gets later. Among equally early operands, pairs that exist already are joined first and
// the rest at random, so that later passes see other structures. `work` grows by an estimate of
// the nanoseconds spent.
Aig balance(const Aig& net, std::mt19937_64& rng, std::uint64_t& work,
            const Stop& stop = {});

}  // namespace aig::cpu
