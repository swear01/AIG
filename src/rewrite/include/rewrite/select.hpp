// Candidate selection (docs/architecture.md, 第一階段 選擇).
//
// Candidates are ordered by gain, then by the caller's preferred tie-break.
// Two candidates conflict when their own sets intersect, or when one's own
// set minus its root intersects the other's prot set. Greedy and claim/win
// selection both return compatible candidate indices in ascending order.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "eval/candidate.hpp"

namespace aig {

class CpuExecutor;

struct SelectOptions {
  // Switch to the single-thread greedy tail when fewer candidates are alive
  // or a round keeps fewer winners than this.
  std::uint32_t min_alive = 256;
  std::uint32_t min_winners = 16;
  // Among equal gains, prefer a smaller own.size() + prot.size().
  bool prefer_smaller_footprint = false;
  // Prefer shallower replacement roots, then later roots, on an area plateau.
  bool prefer_shallower_roots = false;
};

struct SelectStats {
  std::uint32_t rounds = 0;         // claim/win rounds executed
  std::uint32_t tail_alive = 0;     // candidates handed to the greedy tail
  std::uint32_t selected = 0;

  SelectStats& operator+=(const SelectStats& other) {
    rounds += other.rounds;
    tail_alive += other.tail_alive;
    selected += other.selected;
    return *this;
  }
};

// Reusable buffers; sized lazily to the node count.
class Selector {
 public:
  // Greedy over the total order. The round thresholds do not apply.
  void greedy(std::span<const Candidate> cands, std::uint32_t num_nodes,
              std::vector<std::uint32_t>& chosen, const SelectOptions& opt = {});
  // Claim/win rounds with a greedy tail. Large rounds use the executor if supplied.
  void rounds(std::span<const Candidate> cands, std::uint32_t num_nodes,
              std::vector<std::uint32_t>& chosen, const SelectOptions& opt = {},
              SelectStats* stats = nullptr, CpuExecutor* executor = nullptr);

 private:
  void order(std::span<const Candidate> cands, const SelectOptions& opt);
  bool conflicts(const Candidate& c) const;
  void mark(const Candidate& c, bool parallel = false);
  void greedy_tail(std::span<const Candidate> cands, std::span<const std::uint32_t> alive,
                   std::vector<std::uint32_t>& chosen);

  static constexpr std::uint8_t kOwn = 1, kOwnNonRoot = 2, kProt = 4;
  std::vector<std::uint32_t> order_;  // candidate indices in total order
  std::vector<std::uint8_t> flags_;   // node -> kOwn|kOwnNonRoot|kProt
  std::vector<std::uint32_t> min_own_, min_own_nr_, min_prot_;
  std::vector<std::uint32_t> alive_, next_;
  std::vector<std::uint8_t> state_;   // per candidate: 0 alive, 1 win, 2 out
};

}  // namespace aig
