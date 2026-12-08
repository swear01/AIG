#include "refactor/refactor.hpp"

#include <algorithm>
#include <array>
#include <exception>
#include <iterator>
#include <utility>

#include "refactor/window.hpp"
#include "rewrite/commit.hpp"

namespace aig {
namespace {

using refactor_detail::Packed;
using refactor_detail::View;

Candidate materialize(const Packed& p, NodeId num_nodes) {
  const auto ref = [num_nodes](Lit lit) {
    const NodeId id = lit_id(lit);
    return id < num_nodes ? RepRef::old_lit(lit)
                          : RepRef::local(id - num_nodes, lit_is_complement(lit));
  };
  Candidate c;
  c.root = p.root;
  c.gain = static_cast<std::int32_t>(p.gain);
  c.new_level = p.new_level;
  c.rep.roots.push_back(p.root);
  c.rep.outputs.push_back(ref(p.output));
  c.rep.ands.reserve(p.n_local);
  for (unsigned i = 0; i < p.n_local; ++i) {
    c.rep.ands.push_back({ref(p.ands[i][0]), ref(p.ands[i][1])});
  }
  c.own.assign(p.own, p.own + p.n_own);
  std::reverse(c.own.begin(), c.own.end());
  c.prot.assign(p.prot, p.prot + p.n_prot);
  std::ranges::sort(c.prot);
  return c;
}

void evaluate(const View& view, const StructHash& hash, NodeId first, NodeId last,
              unsigned max_leaves, std::uint32_t max_depth, bool zero_gain,
              std::vector<Candidate>& candidates, std::span<const std::uint8_t> active) {
  constexpr std::size_t kBatch = 16;
  std::array<Packed, kBatch> batch;
  refactor_detail::Workspace<refactor_detail::kMaxWindow> workspace;
  const auto lookup = [&](Lit a, Lit b) { return hash.find(a, b); };
  while (first < last) {
    std::size_t count = 0;
    for (; first < last && count < batch.size(); ++first) {
      if (!active.empty() && !active[first]) continue;
      if (refactor_detail::evaluate_root(view, first, max_leaves, max_depth, zero_gain,
                                        refactor_detail::kMaxWindow, lookup, batch[count],
                                        workspace)) {
        ++count;
      }
    }
    for (std::size_t i = 0; i < count; ++i) {
      candidates.push_back(materialize(batch[i], view.num_nodes));
    }
  }
}

}  // namespace

Result<Aig> RefactorEngine::round(const Aig& g, std::uint32_t max_depth,
                                 unsigned max_leaves, bool zero_gain) {
  auto result = batch(g, max_depth, max_leaves, zero_gain, {});
  if (zero_gain || !result || result->num_ands() == g.num_ands() ||
      !small_frontier(g.num_ands(), analysis_.depth)) return result;

  Aig prior;
  const Aig* previous = &g;
  for (unsigned i = 0; i < kSmallFrontierBatches; ++i) {
    const auto active = affected_.update(*previous, *result, canon_.old_to_new(),
                                         analysis_.fanout, kSmallFrontierHops);
    auto next = batch(*result, max_depth, max_leaves, false, active);
    if (!next) return next;
    if (next->num_ands() >= result->num_ands()) break;
    prior = std::move(*result);
    previous = &prior;
    result = std::move(next);
  }
  return result;
}

Result<Aig> RefactorEngine::batch(const Aig& g, std::uint32_t max_depth, unsigned max_leaves,
                                  bool zero_gain, std::span<const std::uint8_t> active) {
  if (max_leaves < kRefactorMinLeaves || max_leaves > kRefactorMaxLeaves) {
    return std::unexpected(Error{ErrorCode::kLimit, "invalid refactor cut size"});
  }
  auto& cached = no_candidates_[zero_gain];
  if (active.empty() && cached && cached->max_depth == max_depth && cached->max_leaves == max_leaves &&
      cached->graph == g) return g;
  const bool small = g.num_ands() < 4096;
  if (small) analyze(g, analysis_);
  else analyze(g, analysis_, cpu_, layers_);
  if (max_depth < analysis_.depth) {
    return std::unexpected(Error{ErrorCode::kInvalidGraph, "max depth is below the current depth"});
  }
  const NodeId end = g.num_nodes();
  if (g.num_ands() == 0 || end > (1u << 30)) return g;  // old IDs must fit RepRef
  hash_.build(g);
  const View view{g.fanin0.data(), g.fanin1.data(), analysis_.fanout.data(),
                  analysis_.level.data(), analysis_.rev_level.data(), g.first_and(), end};
  candidates_.clear();

  const auto roots_per_worker = small ? 128u : 512u;
  const auto team = std::min(cpu_.threads(), 1 + (g.num_ands() - 1) / roots_per_worker);
  if (team <= 1) {
    evaluate(view, hash_, g.first_and(), end, max_leaves, max_depth, zero_gain, candidates_, active);
  } else {
    struct Chunk {
      std::vector<Candidate> candidates;
      std::exception_ptr error;
    };
    std::vector<Chunk> chunks(team);
    cpu_.for_each(0, team, 1, [&](std::uint32_t worker) {
      const auto width = g.num_ands() / team;
      const auto extra = g.num_ands() % team;
      const NodeId first = g.first_and() + worker * width + std::min(worker, extra);
      try {
        evaluate(view, hash_, first, first + width + (worker < extra), max_leaves, max_depth,
                 zero_gain, chunks[worker].candidates, active);
      } catch (...) {
        chunks[worker].error = std::current_exception();
      }
    });
    std::size_t count = 0;
    for (const auto& chunk : chunks) {
      if (chunk.error) std::rethrow_exception(chunk.error);
      count += chunk.candidates.size();
    }
    candidates_.reserve(count);
    for (auto& chunk : chunks) {
      candidates_.insert(candidates_.end(), std::make_move_iterator(chunk.candidates.begin()),
                         std::make_move_iterator(chunk.candidates.end()));
    }
  }

  if (candidates_.empty()) {
    if (active.empty() && g.num_nodes() <= 4096) {
      cached = NoCandidates{g, max_depth, max_leaves};
    }
    return g;
  }
  selector_.rounds(candidates_, end, chosen_, {.prefer_smaller_footprint = zero_gain},
                   nullptr, &cpu_);
  return commit(canon_, g, candidates_, chosen_, analysis_.level, max_depth, nullptr,
                analysis_.rev_level);
}

}  // namespace aig
