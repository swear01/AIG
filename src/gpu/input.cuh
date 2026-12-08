// Order check and depth of a host graph, computed on the device after its upload.
#pragma once

#include "internal.cuh"

namespace aig::gpu::detail {

// The lowest offender of each rule of check_topological, in the order it reports them:
// a non-AND node with fanins, an AND with a fanin at or above it, a PO naming a missing
// node. They follow the outputs in the storage of an uploaded graph.
inline constexpr std::size_t kOrderWords = 3;

inline constexpr std::size_t input_words(std::size_t nodes, std::size_t outputs) {
  return 2 * nodes + outputs + kOrderWords;
}

Status begin_order_check(std::uint32_t* found, cudaStream_t stream);
// Checks nodes [begin, begin + nodes) and outputs [first_po, first_po + pos). The ranges
// of one graph may be checked in any order, as they arrive.
Status check_order(AigView graph, NodeId begin, std::uint32_t nodes, std::uint32_t first_po,
                   std::uint32_t pos, std::uint32_t* found, cudaStream_t stream);
// Waits for the checks. No kernel that follows fanins may be launched before this passes.
Result<void> finish_order_check(AigView graph, const std::uint32_t* found, cudaStream_t stream);

// Scratch for measure_depth: counters, one level per node and the links for ranking.
inline constexpr std::size_t kDepthCounters = 4;
std::size_t depth_words(std::size_t nodes);

// Depth of a graph that passed the order check. Walks ID tiles like the resident
// analysis and ranks when that walk stalls.
Status measure_depth(AigView graph, std::uint32_t* work, cudaStream_t stream,
                     std::uint32_t& depth);

// Copies the arrays and checks their order on the device. The depth stays at 0 for the
// caller to fill in. A rejected graph leaves `out` without a view.
Result<void> upload_checked(const Aig& g, DeviceAig& out, cudaStream_t stream);

}  // namespace aig::gpu::detail
