// Commit of the selected candidates (docs/architecture.md, 第一階段 提交 /
// 深度). The winners' replacements go to Canonicalizer::run in one batch. If
// the result is deeper than D, only the winners whose new root level does not
// exceed the old level of their root are kept and the batch is rebuilt.
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "aig/aig.hpp"
#include "aig/canon.hpp"
#include "eval/candidate.hpp"

namespace aig {

struct CommitStats {
  std::uint32_t committed = 0;       // winners in the final graph
  bool depth_fallback = false;       // second commit with non-deepening winners
  std::int64_t gain_sum = 0;         // sum of gains of the committed winners
  std::uint32_t dropped = 0;         // winners dropped by the canonicalizer (dependency cycle); not in committed/gain_sum
  std::uint64_t canon_ns = 0;        // time inside Canonicalizer::run
  std::uint64_t total_ns = 0;        // whole commit()
};

struct SnapshotLevels {
  std::span<const std::uint32_t> forward;
  std::span<const std::uint32_t> reverse;
};

// Called only when commit needs a depth retry. Each span must have at least
// g.num_nodes() entries and remain valid until commit returns.
using ReadSnapshotLevels = std::function<Result<SnapshotLevels>()>;

// `winners` are indices into `cands`, ascending. `old_levels` are the
// snapshot levels the candidates were evaluated against. On error the input
// graph is untouched (it is const) and the caller keeps its snapshot.
// In debug builds also checks removed ANDs >= sum of gains.
Result<Aig> commit(Canonicalizer& canon, const Aig& g, std::span<const Candidate> cands,
                   std::span<const std::uint32_t> winners,
                   std::span<const std::uint32_t> old_levels, std::uint32_t max_depth,
                   CommitStats* stats = nullptr,
                   std::span<const std::uint32_t> rev_levels = {},
                   const ReadSnapshotLevels& read_levels = {});

}  // namespace aig
