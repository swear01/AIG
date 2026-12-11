#include "gpu/rewrite.hpp"

#include "alap.cuh"
#include "followup.cuh"
#include "fraig.cuh"
#include "sopbalance.cuh"
#include "input.cuh"

namespace aig::gpu {

std::size_t RewriteEngine::device_bytes() const {
  auto bytes = analysis_.bytes() + cuts_.bytes() + evaluator_.bytes() +
               (alap_ ? alap_->bytes() : 0) + followup_info_.bytes() + found_device_.bytes() +
               (followup_ ? followup_->bytes() : 0) + (fraig_ ? fraig_->bytes() : 0) +
               (sop_balance_ ? sop_balance_->bytes() : 0) +
               scan_scratch_.bytes() +
               ranked_commit_.pruned.bytes() + ranked_commit_.seed.bytes() + checkpoint_bytes();
  for (const auto& graph : graphs_) bytes += graph.bytes();
  return bytes;
}

void RewriteEngine::fit_workspaces(std::uint32_t nodes) {
  // Only a graph without checkpoints is replaced; a graph as large as the last ones reuses
  // the buffers they grew, so repeated runs of one graph keep their speed.
  if (published_ >= 0 || versions_ || nodes >= sized_nodes_) return;
  // A failure leaves buffers for the OOM recovery of the next pass.
  if (!discard_workspaces(-1)) return;
  evaluator_.refactor_density_[0] = evaluator_.refactor_density_[1] = {};
  balance_density_ = 0;
  sized_nodes_ = 0;
}

Result<void> RewriteEngine::upload_input(const Aig& input, int slot) {
  sized_nodes_ = std::max(sized_nodes_, input.num_nodes());
  auto uploaded = detail::upload_checked(input, graphs_[slot], nullptr);
  if (!uploaded) drop_input(slot);
  return uploaded;
}

Result<void> RewriteEngine::admit_input(int slot, std::uint32_t depth, std::uint32_t max_depth) {
  if (max_depth < depth) {
    drop_input(slot);
    return std::unexpected(Error{ErrorCode::kInvalidGraph, "max depth is below the current depth"});
  }
  graphs_[slot].depth_ = depth;
  return {};
}

Result<void> RewriteEngine::admit_analyzed_input(int slot, std::uint32_t max_depth) {
  if (analysis_.revision_ != graphs_[slot].revision_ || !analysis_.view().depth) {
    drop_input(slot);
    return std::unexpected(Error{ErrorCode::kUnsupported, "the uploaded graph has no analysis"});
  }
  std::uint32_t depth = 0;
  if (auto status = detail::copy_and_wait(&depth, analysis_.view().depth, sizeof(depth),
                                          cudaMemcpyDeviceToHost, nullptr); !status) {
    drop_input(slot);
    return std::unexpected(Error{ErrorCode::kUnsupported, status.error()});
  }
  return admit_input(slot, depth, max_depth);
}

// A graph that was never published leaves nothing behind: not its arrays, and not the
// analysis that measured it. `slot` is the free slot the input was uploaded to, never the
// published one.
void RewriteEngine::drop_input(int slot) {
  auto& graph = graphs_[slot];
  if (analysis_.revision_ == graph.revision_) {
    analysis_.view_ = {};
    analysis_.revision_ = 0;
    analysis_.ranked_revision_ = 0;
    static_cast<void>(analysis_.storage_.discard());
    static_cast<void>(analysis_.rank_scratch_.discard());
  }
  graph.set_resident({}, 0);
  static_cast<void>(graph.storage_.discard());
}

}  // namespace aig::gpu
