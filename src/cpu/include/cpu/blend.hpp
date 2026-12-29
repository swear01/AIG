// Combines circuits of the same function into one that takes every signal from the version where
// it costs the least.
#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "aig/aig.hpp"
#include "cpu/stop.hpp"

namespace aig::cpu {

// Collects the ways in which the versions build each function of the inputs. Starts from the
// first version and changes the way of one gate at a time while the circuit shrinks. No output
// gets later than `depth` levels, unless the first version is deeper. Functions are compared by
// digests, as in sweep(). `work` grows by an estimate of the nanoseconds spent.
Aig blend(const std::vector<Aig>& versions, int depth, std::mt19937_64& rng,
          std::uint64_t& work, const Stop& stop = {});

}  // namespace aig::cpu
