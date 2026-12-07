#pragma once

#include "internal.cuh"

namespace aig::gpu::detail {

struct PackedCut {
  NodeId leaves[kMaxCutLeaves];
  std::uint32_t meta;
};
static_assert(sizeof(PackedCut) == (kMaxCutLeaves + 1) * sizeof(std::uint32_t));

struct AlapCuts {
  Status prepare(AigView g, AnalysisView a, unsigned depth, bool recycle, cudaStream_t stream);
  void enumerate(AigView g, AnalysisView a, unsigned layer, cudaStream_t stream);
  void release_slots(unsigned layer, cudaStream_t stream);
  Status discard();

  const NodeId* nodes(unsigned layer) const { return order + begin[layer]; }
  unsigned width(unsigned layer) const { return begin[layer + 1] - begin[layer]; }

  WordBuffer schedule, pool;
  std::vector<unsigned> begin, end;
  NodeId* order = nullptr;
  NodeId* expired = nullptr;
  NodeId* place = nullptr;
  NodeId* free_slots = nullptr;
  // Only the ALAP kernels use this view. Stored cuts are consecutive within
  // a physical slot, with the metadata word immediately after each cut's leaves.
  CutView cuts;
  unsigned capacity = 0;
  unsigned peak_live = 0;
  bool recycle = false;
};

}  // namespace aig::gpu::detail
