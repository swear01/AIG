// Follow-up rounds of one rewrite or refactor pass. They edit the committed graph in place:
// node IDs stay fixed, new ANDs are appended, dead nodes stay behind as holes, and the
// structural hash, the fanout counts and the levels are updated only where a round touched
// them. One renumbering at the end of the pass restores the compact topological form.
#pragma once

#include "commit.cuh"
#include "gpu/evaluate.hpp"
#include "hash.cuh"
#include "internal.cuh"
#include "selection.cuh"

namespace aig::gpu::detail {

class Followup {
 public:
  // The graph arrays hold `capacity` nodes each and are edited in place. `hash` holds
  // exactly the ANDs of the graph, and `analysis` its fanout counts and exact levels.
  Status begin(Lit* fanin0, Lit* fanin1, Lit* pos, AigView graph, std::uint32_t capacity,
               AnalysisView analysis, const std::uint32_t* info, HashView hash);
  // Lists the roots whose best candidate can differ from the last evaluation.
  Status frontier(std::uint32_t& active);
  // Applies the winners. `shrank` reports whether the AND count fell.
  Status commit(const ReplacementRecord* records, std::uint32_t winners, bool& shrank);
  // Writes the graph in topological ID order without holes. With `info`, the roots listed
  // by the last frontier() are carried over as kInfoCarry.
  Status finish(WordBuffer& scratch, WordBuffer& output, AigView& view, WordBuffer* info);
  Status discard();

  FollowupInput input() const;
  std::uint32_t ands() const { return live_ands_; }
  bool edited() const { return edited_; }
  // Whether the node slots hold every AND the winners may add. A graph from finish()
  // always does: the winners remove more ANDs than they add.
  Status fits(const ReplacementRecord* records, std::uint32_t winners, bool& fits);
  // Rebuilds the hash without the keys of removed nodes when it could fill up.
  Status make_room();
  std::size_t bytes() const { return words_.bytes() + flags_.bytes(); }

  // Edges that end at a removed node or do not fall in level. A test reads this.
  Status broken_edges(std::uint32_t& edges) const;

  struct Counts {
    std::uint32_t rounds = 0, committed = 0, dropped = 0, created = 0, removed = 0;
  };
  const Counts& counts() const { return counts_; }

  struct View;

 private:
  View view() const;

  mutable WordBuffer words_, flags_;
  Lit* fanin0_ = nullptr;
  Lit* fanin1_ = nullptr;
  Lit* pos_ = nullptr;
  HashView hash_{};
  const std::uint32_t* depth_ = nullptr;
  NodeId first_and_ = 0;
  std::uint32_t po_count_ = 0, capacity_ = 0, count_ = 0, live_ands_ = 0;
  std::uint32_t active_ = 0, hash_keys_ = 0;
  // A changed node reaches the roots this many fanout hops above it, the depth a 4-leaf
  // cut looks down.
  unsigned hops_ = 4;
  bool edited_ = false;
  Counts counts_;
};

}  // namespace aig::gpu::detail
