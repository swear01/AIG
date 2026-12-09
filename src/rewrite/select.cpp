#include "rewrite/select.hpp"

#include <algorithm>
#include <atomic>
#include <limits>

#include "analysis/cpu_executor.hpp"

namespace aig {

namespace {
constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t kSelectGrain = 2048;
constexpr std::uint32_t kParallelCandidates = 8192;

static_assert(std::atomic_ref<std::uint32_t>::required_alignment <= alignof(std::uint32_t));
static_assert(std::atomic_ref<std::uint8_t>::required_alignment <= alignof(std::uint8_t));

void claim_min(std::uint32_t& slot, std::uint32_t rank, bool parallel) {
  if (!parallel) {
    slot = std::min(slot, rank);
    return;
  }
  std::atomic_ref ref(slot);
  std::uint32_t previous = ref.load(std::memory_order_relaxed);
  while (rank < previous &&
         !ref.compare_exchange_weak(previous, rank, std::memory_order_relaxed)) {}
}

void clear_claim(std::uint32_t& slot, std::uint32_t rank, bool parallel) {
  if (!parallel) {
    slot = kNone;
    return;
  }
  // Only the candidate holding this slot clears it.
  std::atomic_ref ref(slot);
  if (ref.load(std::memory_order_relaxed) == rank) ref.store(kNone, std::memory_order_relaxed);
}

void mark_bits(std::uint8_t& slot, std::uint8_t bits, bool parallel) {
  if (!parallel) {
    slot |= bits;
    return;
  }
  // Compatible winners can still share protected nodes or protect a winner's root.
  std::atomic_ref ref(slot);
  if ((ref.load(std::memory_order_relaxed) & bits) != bits) {
    ref.fetch_or(bits, std::memory_order_relaxed);
  }
}
}  // namespace

void Selector::order(std::span<const Candidate> cands, const SelectOptions& opt) {
  const auto n = static_cast<std::uint32_t>(cands.size());
  order_.resize(n);
  for (std::uint32_t i = 0; i < n; ++i) order_[i] = i;
  std::sort(order_.begin(), order_.end(), [&](std::uint32_t a, std::uint32_t b) {
    if (cands[a].gain != cands[b].gain) return cands[a].gain > cands[b].gain;
    if (opt.prefer_shallower_roots) {
      if (cands[a].new_level != cands[b].new_level) return cands[a].new_level < cands[b].new_level;
      return cands[a].root > cands[b].root;
    }
    if (opt.prefer_smaller_footprint) {
      const auto footprint_a = cands[a].own.size() + cands[a].prot.size();
      const auto footprint_b = cands[b].own.size() + cands[b].prot.size();
      if (footprint_a != footprint_b) return footprint_a < footprint_b;
    }
    return cands[a].root < cands[b].root;
  });
}

// Conflict with the candidates marked in flags_.
bool Selector::conflicts(const Candidate& c) const {
  for (NodeId v : c.own) {
    const std::uint8_t f = flags_[v];
    if ((f & kOwn) || (v != c.shared_root() && (f & kProt))) return true;
  }
  for (NodeId p : c.prot) {
    if (flags_[p] & kOwnNonRoot) return true;
  }
  return false;
}

void Selector::mark(const Candidate& c, bool parallel) {
  for (NodeId v : c.own) mark_bits(flags_[v], (v == c.shared_root()) ? kOwn : (kOwn | kOwnNonRoot), parallel);
  for (NodeId p : c.prot) mark_bits(flags_[p], kProt, parallel);
}

// Greedy over the survivors in total order, on top of the existing marks.
void Selector::greedy_tail(std::span<const Candidate> cands,
                           std::span<const std::uint32_t> alive,
                           std::vector<std::uint32_t>& chosen) {
  for (std::uint32_t idx : alive) {
    if (conflicts(cands[idx])) continue;
    chosen.push_back(idx);
    mark(cands[idx]);
  }
}

void Selector::greedy(std::span<const Candidate> cands, std::uint32_t num_nodes,
                      std::vector<std::uint32_t>& chosen, const SelectOptions& opt) {
  chosen.clear();
  if (cands.empty()) return;
  order(cands, opt);
  flags_.assign(num_nodes, 0);
  chosen.reserve(cands.size());
  greedy_tail(cands, order_, chosen);
  std::sort(chosen.begin(), chosen.end());
}

void Selector::rounds(std::span<const Candidate> cands, std::uint32_t num_nodes,
                      std::vector<std::uint32_t>& chosen, const SelectOptions& opt,
                      SelectStats* stats, CpuExecutor* executor) {
  chosen.clear();
  SelectStats local;
  const auto n = static_cast<std::uint32_t>(cands.size());
  const auto min_alive = executor ? std::max(opt.min_alive, kParallelCandidates) : opt.min_alive;
  if (n == 0 || n < min_alive || (executor && executor->threads() == 1)) {
    greedy(cands, num_nodes, chosen, opt);
    local.tail_alive = n;
    local.selected = static_cast<std::uint32_t>(chosen.size());
    if (stats) *stats = local;
    return;
  }
  order(cands, opt);
  flags_.assign(num_nodes, 0);
  min_own_.assign(num_nodes, kNone);
  min_own_nr_.assign(num_nodes, kNone);
  min_prot_.assign(num_nodes, kNone);
  state_.assign(n, 0);
  alive_ = order_;  // stays in total order
  next_.reserve(n);
  chosen.reserve(n);

  while (!alive_.empty() && alive_.size() >= min_alive) {
    const auto count = static_cast<std::uint32_t>(alive_.size());
    const bool parallel = executor != nullptr;
    const auto for_alive = [&](auto operation) {
      if (parallel) {
        executor->for_each(0, count, kSelectGrain,
                           [&](std::uint32_t i) { operation(alive_[i], i); });
      } else {
        for (std::uint32_t i = 0; i < count; ++i) operation(alive_[i], i);
      }
    };
    // Claim: every alive candidate records its rank on the nodes it touches.
    for_alive([&](std::uint32_t idx, std::uint32_t r) {
      const Candidate& c = cands[idx];
      for (NodeId v : c.own) {
        claim_min(min_own_[v], r, parallel);
        if (v != c.shared_root()) claim_min(min_own_nr_[v], r, parallel);
      }
      for (NodeId p : c.prot) claim_min(min_prot_[p], r, parallel);
    });
    // Win: no alive conflicting candidate with a smaller rank.
    for_alive([&](std::uint32_t idx, std::uint32_t r) {
      const Candidate& c = cands[idx];
      for (NodeId v : c.own) {
        if (min_own_[v] < r || (v != c.shared_root() && min_prot_[v] < r)) return;
      }
      for (NodeId p : c.prot) {
        if (min_own_nr_[p] < r) return;
      }
      state_[idx] = 1;
      mark(c, parallel);
    });
    for_alive([&](std::uint32_t idx, std::uint32_t) {
      if (state_[idx] == 0 && conflicts(cands[idx])) state_[idx] = 2;
    });

    ++local.rounds;
    std::uint32_t winners = 0;
    next_.clear();
    for (std::uint32_t idx : alive_) {
      if (state_[idx] == 0) next_.push_back(idx);
      if (state_[idx] == 1) {
        chosen.push_back(idx);
        ++winners;
      }
    }
    const bool again = !next_.empty() && next_.size() >= min_alive && winners >= opt.min_winners;
    if (again) {
      // Claim buffers are only needed again if we run another round.
      for_alive([&](std::uint32_t idx, std::uint32_t r) {
        const Candidate& c = cands[idx];
        for (NodeId v : c.own) {
          clear_claim(min_own_[v], r, parallel);
          if (v != c.shared_root()) clear_claim(min_own_nr_[v], r, parallel);
        }
        for (NodeId p : c.prot) clear_claim(min_prot_[p], r, parallel);
      });
    }
    alive_.swap(next_);
    if (!again) break;
  }

  local.tail_alive = static_cast<std::uint32_t>(alive_.size());
  greedy_tail(cands, alive_, chosen);
  std::sort(chosen.begin(), chosen.end());
  local.selected = static_cast<std::uint32_t>(chosen.size());
  if (stats) *stats = local;
}

}  // namespace aig
