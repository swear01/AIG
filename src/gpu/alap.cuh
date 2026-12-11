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
  std::expected<bool, std::string> prepare(AigView g, AnalysisView a, unsigned depth,
                                           cudaStream_t stream);
  // Cuts searched independently for each AND, one chunk of roots per batch. A chunk holds
  // as many roots as the device keeps resident, so a launch is about one wave of searches
  // and the table never exceeds that, however large the graph.
  Status prepare_independent(AigView g, cudaStream_t stream);
  Status enumerate(AigView g, AnalysisView a, unsigned first, unsigned next, cudaStream_t stream);
  Status release_slots(unsigned first, unsigned next, cudaStream_t stream);
  Status discard();

  // Every buffer is released once its pass has read it, so none holds live contents here.
  Status reserve(WordBuffer& buffer, std::size_t words) { return buffer.reserve_released(words); }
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
    independent = false;
    first_root = 0;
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
  // Independent mode: batch b holds the ANDs first_root + begin[b] up to first_root + begin[b+1]
  // and the cut table follows that list. There is no schedule and no slot recycling.
  bool independent = false;
  NodeId first_root = 0;
  NodeId root_base(unsigned batch) const { return first_root + begin[batch]; }
};

}  // namespace aig::gpu::detail
