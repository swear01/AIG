// Fixed sequences of passes over whole circuits, one per thread, for the start of a search.
//
// A sequence is a line of steps. Those after "|" repeat, others run once:
//   M<leaves>,<goal>,<exact passes>[t][n]  map: t also splits functions into blocks, n adds noise.
//     goal: 0 as shallow as possible, d+K relative to this depth, a for area only, y.K at that
//     share of the way from the shallowest depth so far to the depth of the start
//   w, f       rewrite over cuts of four signals, or factor cuts of ten
//   s<leaves>,<added>  resubstitution with at most so many new gates
//     z after these also takes replacements that save nothing, k lets outputs get later
//   b          balance
//   e<K>       K area steps of the engine per gate, k as above
//   R, X, F.K  go back to the start, to any circuit of the front, or to that of a depth as for y
#pragma once

#include <span>

namespace aig::search {

// The most useful sequences first: each adds what those before it miss.
std::span<const char* const> flows();

}  // namespace aig::search
