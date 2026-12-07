#pragma once

#include "internal.cuh"

namespace aig::gpu::detail {

struct PackedCut {
  NodeId leaves[kMaxCutLeaves];
  std::uint32_t meta;
};
static_assert(sizeof(PackedCut) == (kMaxCutLeaves + 1) * sizeof(std::uint32_t));

struct AlapCuts {
  // False means the output-depth schedule cannot cover this snapshot.
  // Retained buffers stay allocated for the next snapshot.
  std::expected<bool, std::string> prepare(AigView g, AnalysisView a, unsigned depth,
                                           cudaStream_t stream, bool retain = false);
  Status enumerate(AigView g, AnalysisView a, unsigned first, unsigned next, cudaStream_t stream);
  Status release_slots(unsigned first, unsigned next, cudaStream_t stream);
  Status discard();

  // Snapshot sizes drift between passes. Retained buffers grow with headroom so
  // that a slightly larger snapshot does not reallocate all of them.
  Status reserve(WordBuffer& buffer, std::size_t words) {
    if (words * sizeof(std::uint32_t) <= buffer.bytes()) return {};
    return buffer.reserve(retain ? words + words / 16 : words);
  }
  std::size_t bytes() const {
    return schedule.bytes() + pool.bytes() + scratch.bytes() + winners.bytes();
  }
  const NodeId* nodes(unsigned layer) const {
    return layer < begin.size() && order ? order + begin[layer] : nullptr;
  }
  unsigned width(unsigned layer) const {
    return layer + 1 < begin.size() ? begin[layer + 1] - begin[layer] : 0;
  }
  void reset_views() {
    order = expired = place = free_slots = nullptr;
    device_begin = nullptr;
    begin.clear();
    end.clear();
    batches.clear();
    capacity = 0;
    cuts = {};
  }

  // winners holds the matched cut of each stored match.
  WordBuffer schedule, pool, scratch, winners;
  std::vector<unsigned> begin, end, batches;
  const unsigned* device_begin = nullptr;
  NodeId* order = nullptr;
  NodeId* expired = nullptr;
  NodeId* place = nullptr;
  NodeId* free_slots = nullptr;
  // Only the ALAP kernels use this view. Stored cuts are consecutive within
  // a physical slot, with the metadata word immediately after each cut's leaves.
  CutView cuts;
  unsigned capacity = 0;
  bool retain = false;
};

}  // namespace aig::gpu::detail
