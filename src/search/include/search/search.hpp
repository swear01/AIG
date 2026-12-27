// Parallel search for a depth-area front of small circuits (see engine.hpp).
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <vector>

#include "aig/aig.hpp"
#include "search/engine.hpp"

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
};

struct Report {
  // Exchanges that count: Options::epochs to repeat the run. 0: a limit passed before the first
  // one, and the result holds only the starts.
  std::uint64_t epochs = 0;
  double cpu_seconds = 0;
  double wall_seconds = 0;
  std::vector<Counts> threads;
  // By kind of episode (1: below the front, 2: rebuilt first, 4: from an input circuit, 8: until
  // stuck) and levels between its start and its goal: episodes, those that improved the own
  // front, estimated seconds, and summed log area ratio per depth, weighted by 1/depth.
  std::map<std::pair<int, int>, std::array<double, 4>> yields;
};

// The smallest circuit found per depth, without those that a shallower one matches in area.
using Front = std::map<int, Aig>;

// Every circuit in `starts` must compute the same function; at least one is needed.
//
// Threads work alone and exchange their fronts after equal amounts of estimated work, in thread
// order. The result therefore depends only on the starts, the options and the number of
// exchanges, not on timing. Time limits are checked at exchanges only.
Front search(const std::vector<Aig>& starts, const Options& options, Report* report = nullptr);

// Whether two circuits have the same outputs for every input, by simulation from scratch.
bool equivalent(const Aig& a, const Aig& b);

}  // namespace aig::search
