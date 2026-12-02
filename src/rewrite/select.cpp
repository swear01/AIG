#include "rewrite/select.hpp"

#include <algorithm>
#include <limits>

namespace aig {

namespace {
constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
}

void Selector::rank(std::span<const Candidate> cands) {
  const auto n = static_cast<std::uint32_t>(cands.size());
  order_.resize(n);
  for (std::uint32_t i = 0; i < n; ++i) order_[i] = i;
  std::sort(order_.begin(), order_.end(), [&](std::uint32_t a, std::uint32_t b) {
    if (cands[a].gain != cands[b].gain) return cands[a].gain > cands[b].gain;
    return cands[a].root < cands[b].root;
  });
  rank_.resize(n);
  for (std::uint32_t r = 0; r < n; ++r) rank_[order_[r]] = r;
}

// Conflict with the candidates marked in flags_.
bool Selector::conflicts(const Candidate& c) const {
  for (NodeId v : c.own) {
    const std::uint8_t f = flags_[v];
    if ((f & kOwn) || (v != c.root && (f & kProt))) return true;
  }
  for (NodeId p : c.prot) {
    if (flags_[p] & kOwnNonRoot) return true;
  }
  return false;
}

void Selector::mark(const Candidate& c) {
  for (NodeId v : c.own) flags_[v] |= (v == c.root) ? kOwn : (kOwn | kOwnNonRoot);
  for (NodeId p : c.prot) flags_[p] |= kProt;
}

void Selector::unmark(const Candidate& c) {
  for (NodeId v : c.own) flags_[v] = 0;
  for (NodeId p : c.prot) flags_[p] = 0;
}

// Greedy over the candidates with state_ == 0, in total order, on top of the
// marks already in flags_.
void Selector::greedy_tail(std::span<const Candidate> cands,
                           std::vector<std::uint32_t>& chosen) {
  for (std::uint32_t idx : order_) {
    if (state_[idx] != 0) continue;
    if (conflicts(cands[idx])) { state_[idx] = 2; continue; }
    state_[idx] = 1;
    chosen.push_back(idx);
    mark(cands[idx]);
  }
}

void Selector::greedy(std::span<const Candidate> cands, std::uint32_t num_nodes,
                      std::vector<std::uint32_t>& chosen) {
  chosen.clear();
  rank(cands);
  flags_.assign(num_nodes, 0);
  state_.assign(cands.size(), 0);
  greedy_tail(cands, chosen);
  for (std::uint32_t idx : chosen) unmark(cands[idx]);
  std::sort(chosen.begin(), chosen.end());
}

void Selector::rounds(std::span<const Candidate> cands, std::uint32_t num_nodes,
                      std::vector<std::uint32_t>& chosen, const SelectOptions& opt,
                      SelectStats* stats) {
  chosen.clear();
  SelectStats local;
  rank(cands);
  const auto n = static_cast<std::uint32_t>(cands.size());
  flags_.assign(num_nodes, 0);
  min_own_.assign(num_nodes, kNone);
  min_own_nr_.assign(num_nodes, kNone);
  min_prot_.assign(num_nodes, kNone);
  state_.assign(n, 0);
  alive_ = order_;  // stays in total order

  while (!alive_.empty() && alive_.size() >= opt.min_alive) {
    // Claim: every alive candidate records its rank on the nodes it touches.
    for (std::uint32_t idx : alive_) {
      const Candidate& c = cands[idx];
      const std::uint32_t r = rank_[idx];
      for (NodeId v : c.own) {
        min_own_[v] = std::min(min_own_[v], r);
        if (v != c.root) min_own_nr_[v] = std::min(min_own_nr_[v], r);
      }
      for (NodeId p : c.prot) min_prot_[p] = std::min(min_prot_[p], r);
    }
    // Win: no alive conflicting candidate with a smaller rank.
    winners_.clear();
    for (std::uint32_t idx : alive_) {
      const Candidate& c = cands[idx];
      const std::uint32_t r = rank_[idx];
      bool beaten = false;
      for (NodeId v : c.own) {
        if (min_own_[v] < r || (v != c.root && min_prot_[v] < r)) { beaten = true; break; }
      }
      for (NodeId p : c.prot) {
        if (beaten) break;
        beaten = min_own_nr_[p] < r;
      }
      if (!beaten) winners_.push_back(idx);
    }
    for (std::uint32_t idx : alive_) {
      const Candidate& c = cands[idx];
      for (NodeId v : c.own) min_own_[v] = min_own_nr_[v] = kNone;
      for (NodeId p : c.prot) min_prot_[p] = kNone;
    }
    ++local.rounds;
    // Winners never conflict with each other (the smaller rank would have
    // beaten the larger one). Mark them, then knock out their conflicters.
    for (std::uint32_t idx : winners_) {
      state_[idx] = 1;
      chosen.push_back(idx);
      mark(cands[idx]);
    }
    next_.clear();
    for (std::uint32_t idx : alive_) {
      if (state_[idx] != 0) continue;
      if (conflicts(cands[idx])) state_[idx] = 2;
      else next_.push_back(idx);
    }
    alive_.swap(next_);
    if (winners_.size() < opt.min_winners) break;
  }

  // Survivors were already cleared against every winner's marks, so the
  // greedy tail on top of those marks gives the exact greedy result.
  local.tail_alive = static_cast<std::uint32_t>(alive_.size());
  greedy_tail(cands, chosen);
  for (std::uint32_t idx : chosen) unmark(cands[idx]);
  std::sort(chosen.begin(), chosen.end());
  local.selected = static_cast<std::uint32_t>(chosen.size());
  if (stats) *stats = local;
}

}  // namespace aig
