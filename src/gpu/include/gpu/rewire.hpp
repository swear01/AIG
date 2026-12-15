// `rewire`: windowed redundancy addition and removal (RAR) on the GPU. See
// docs/architecture.md, `rewire`.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "aig/aig.hpp"

namespace aig::gpu {

inline constexpr unsigned kRewireMinLeaves = 6, kRewireMaxLeaves = 16, kRewireDefaultLeaves = 11;
inline constexpr unsigned kRewireMinWindow = 3, kRewireMaxWindow = 2048, kRewireDefaultWindow = 96;
inline constexpr unsigned kRewireMinFanins = 2, kRewireMaxFanins = 12, kRewireDefaultFanins = 8;
inline constexpr unsigned kRewireMaxAdds = 8, kRewireDefaultAdds = 4;
inline constexpr unsigned kRewireMaxChains = 64;

struct RewireOptions {
  unsigned leaves = kRewireDefaultLeaves;   // -K: leaf limit of a window (2^K minterms)
  unsigned window = kRewireDefaultWindow;   // -N: ANDs a window may hold
  unsigned fanins = kRewireDefaultFanins;   // -F: fanin limit of a multi-input AND
  unsigned adds = kRewireDefaultAdds;       // -G: fanins added to one node per move
  unsigned locality = 0;                    // -L: candidate distance in edges, 0 = whole window
  unsigned rounds = 10;                     // -I: window selections; each re-cuts the graph
  std::uint32_t moves = 2000;               // -M: move limit per window and round
  unsigned patience = 20;                   // -P: a chain stops after P x supernodes rejected moves, 0 = off
  unsigned chains = 1;                      // -C: independent seeds per window, best one kept
  std::uint32_t seed = 1;                   // -S
  double seconds = 0;                       // -T: stop starting rounds after this long, 0 = off
};

// One round. Times are wall-clock nanoseconds.
struct RewireRound {
  std::uint32_t ands_before = 0, ands_after = 0;
  std::uint32_t windows = 0, applied = 0, dropped = 0;
  std::uint64_t window_ands = 0;  // ANDs inside all windows
  std::uint64_t accepted = 0;     // moves the kernels accepted
  std::uint64_t select_ns = 0, kernel_ns = 0, rebuild_ns = 0, total_ns = 0;
};

struct RewireReport {
  std::vector<RewireRound> rounds;
};

// Rewires `input` and returns a canonical graph with the same outputs. A round that adds
// ANDs or exceeds `max_depth` is discarded, so the result has no more ANDs than the
// canonical input and at most `max_depth` levels (the window moves never raise a node's
// level, so the depth never rises).
Result<Aig> rewire(const Aig& input, std::uint32_t max_depth, const RewireOptions& options,
                   RewireReport* report = nullptr);

}  // namespace aig::gpu
