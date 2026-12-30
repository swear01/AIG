// Parallel search for a depth-area front of small circuits (see engine.hpp).
#pragma once

#include <cstdint>
#include <map>
#include <functional>
#include <vector>

#include "aig/aig.hpp"
#include "search/front.hpp"

namespace aig::search {

struct Options {
  Settings settings;
  std::uint64_t seed = 1;
  int threads = 1;
  int max_depth = 64;        // no time goes to deeper circuits, unless all are deeper
  double epoch_ms = 500;     // estimated work of one thread between exchanges
  std::uint64_t epochs = 0;  // stop after this many exchanges; 0: no limit
  // Stop once the process has used this much CPU, including the time before the search, or this
  // much wall time has passed since the search began (0: no limit). Without a fixed epoch
  // count, retain verified improvements even between exchanges.
  double cpu_seconds = 0;
  double wall_seconds = 0;
  // Called once per complete exchange under the exchange lock. Null means no changes.
  std::function<void(const Front&, const Front*)> publish{};
  // Timed runs stream improvements under the same lock. In this mode publish
  // only signals completed exchanges (null next); it does not resend points.
  std::function<void(const Aig&)> improvement{};
  // Captured before entering a restricted worker which cannot query procfs.
  std::uint64_t available_bytes = 0;
  Front* partial = nullptr;  // receives retained results on worker or launch failure
};

struct Report {
  // Completed exchanges. Timed runs can return improvements even at zero.
  std::uint64_t epochs = 0;
  double cpu_seconds = 0;
  double wall_seconds = 0;
  std::vector<Counts> threads;
  std::uint64_t rejected_passes = 0;  // invalid whole-circuit transformations, including starts
};

// Every circuit in `starts` must compute the same function; at least one is needed.
//
// Threads work alone and exchange their fronts after equal amounts of estimated work, in thread
// order. A thread uses what the others found Settings::lag exchanges ago and waits only for that.
// Only fixed-epoch results are independent of timing. Workers still exchange their
// findings at the same boundaries when a timed run also publishes them immediately.
Front search(const std::vector<Aig>& starts, const Options& options, Report* report = nullptr);

// Whether two circuits have the same outputs for every input, by simulation from scratch.
bool equivalent(const Aig& a, const Aig& b);

}  // namespace aig::search
