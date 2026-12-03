// Commit of the selected candidates (docs/architecture.md, 第一階段 提交 /
// 深度). Canonicalize the winners in one batch and repair any depth overflow.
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
  bool depth_fallback = false;       // CPU used the final non-deepening retry
  std::int64_t gain_sum = 0;         // sum of gains of the committed winners
  std::uint32_t dropped = 0;         // winners dropped by the canonicalizer (dependency cycle); not in committed/gain_sum
  std::uint64_t canon_ns = 0;        // time inside Canonicalizer::run
  std::uint64_t total_ns = 0;        // whole commit()
  std::uint32_t depth_retries = 0;   // additional canonicalizations for the depth bound
  std::uint32_t depth_dropped = 0;   // winners excluded from the returned batch by depth repair
  std::uint32_t depth_fallback_dropped = 0;  // depth_dropped when the final fallback was used

  CommitStats& operator+=(const CommitStats& other) {
    committed += other.committed;
    depth_fallback |= other.depth_fallback;
    gain_sum += other.gain_sum;
    dropped += other.dropped;
    canon_ns += other.canon_ns;
    total_ns += other.total_ns;
    depth_retries += other.depth_retries;
    depth_dropped += other.depth_dropped;
    depth_fallback_dropped += other.depth_fallback_dropped;
    return *this;
  }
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
