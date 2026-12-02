// Candidate selection (docs/architecture.md, 第一階段 選擇).
//
// Total order: gain descending, then root ID ascending (roots are unique).
// Two candidates conflict when their own sets intersect, or when one's own
// set minus its root intersects the other's prot set. The selection is the
// greedy pass over the total order that keeps every candidate that does not
// conflict with an earlier kept one. select_rounds() computes the same set
// with CULS-fast style claim/win rounds. Both return indices into the input
// in ascending order (the input is ordered by root ID).
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "eval/candidate.hpp"

namespace aig {

struct SelectOptions {
  // Switch to the single-thread greedy tail when fewer candidates are alive
  // or a round keeps fewer winners than this. Affects speed only.
  std::uint32_t min_alive = 256;
  std::uint32_t min_winners = 16;
};

struct SelectStats {
  std::uint32_t rounds = 0;         // claim/win rounds executed
  std::uint32_t tail_alive = 0;     // candidates handed to the greedy tail
  std::uint32_t selected = 0;
};

// Reusable buffers; sized lazily to the node count.
class Selector {
 public:
  // Reference: greedy over the total order.
  void greedy(std::span<const Candidate> cands, std::uint32_t num_nodes,
              std::vector<std::uint32_t>& chosen);
  // Claim/win rounds with greedy tail; identical result to greedy().
  void rounds(std::span<const Candidate> cands, std::uint32_t num_nodes,
              std::vector<std::uint32_t>& chosen, const SelectOptions& opt = {},
              SelectStats* stats = nullptr);

 private:
  void rank(std::span<const Candidate> cands);
  bool conflicts(const Candidate& c) const;
  void mark(const Candidate& c);
  void unmark(const Candidate& c);
  void greedy_tail(std::span<const Candidate> cands, std::vector<std::uint32_t>& chosen);

  static constexpr std::uint8_t kOwn = 1, kOwnNonRoot = 2, kProt = 4;
  std::vector<std::uint32_t> order_;  // candidate indices in total order
  std::vector<std::uint32_t> rank_;   // index -> position in order_
  std::vector<std::uint8_t> flags_;   // node -> kOwn|kOwnNonRoot|kProt
  std::vector<std::uint32_t> min_own_, min_own_nr_, min_prot_;
  std::vector<std::uint32_t> alive_, next_, winners_;
  std::vector<std::uint8_t> state_;   // per candidate: 0 alive, 1 win, 2 out
};

}  // namespace aig
