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
  // much wall time has passed since the search began (0: no limit). What the threads
  // found since the last exchange before that is dropped.
  double cpu_seconds = 0;
  double wall_seconds = 0;
  // Called once per complete exchange under the exchange lock. Null means no changes.
  std::function<void(const Front&, const Front*)> publish{};
  // Captured before entering a restricted worker which cannot query procfs.
  std::uint64_t available_bytes = 0;
  Front* partial = nullptr;  // receives counted results on worker or launch failure
};

struct Report {
  // Exchanges that count: Options::epochs to repeat the run. 0: a limit passed before the first
  // one, and the result holds only the starts.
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
// The result therefore depends only on the starts, the options and the number of exchanges, not
// on timing. Time limits are checked only when all threads have reached an exchange.
Front search(const std::vector<Aig>& starts, const Options& options, Report* report = nullptr);

// Whether two circuits have the same outputs for every input, by simulation from scratch.
bool equivalent(const Aig& a, const Aig& b);

}  // namespace aig::search
