#pragma once

#include <map>
#include <utility>
#include <vector>

#include "search/engine.hpp"

namespace aig::search {

// Non-dominated circuits, keyed by depth. Starts also retain dominated
// circuits and duplicates in their original order.
using Front = std::map<int, Aig>;
using Starts = std::vector<std::pair<int, Aig>>;

struct KeepStats {
  std::uint64_t work = 0;
  std::uint64_t rejected = 0;
};

// Verify even a dominated candidate. A mismatch throws without changing the front.
bool keep(Front& front, const Aig& reference, const Aig& candidate,
          KeepStats* stats = nullptr);
// Fast path for candidates already checked against the same reference.
bool add_verified(Front& front, int depth, const Aig& candidate);

struct Selection {
  int served_depth;  // charge the work here, even for a dive
  int goal;
  const Aig& net;  // borrowed until the caller modifies the front or starts
};

// Select by accumulated work weighted by depth. Missing depths start at zero.
// Uses the incremental engine's RNG, not the whole-circuit pass RNG.
Selection pick(const Front& front, const Starts& starts, std::map<int, double>& spent,
               int max_depth, const Settings& settings, Engine& engine);

}  // namespace aig::search
