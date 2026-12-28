// Follow-up rounds of one rewrite or refactor pass. They edit the committed graph in place:
// node IDs stay fixed, new ANDs are appended, dead nodes stay behind as holes, and the
// structural hash, the fanout counts and the levels are updated only where a round touched
// them. One renumbering at the end of the pass restores the compact topological form.
//
// After the first frontier the commit lists the nodes whose marks it sets. The next
// frontier walks their users index or scans fanins for a hop with a wide fanout. The
// commit uses the same index to move users. Every kernel reads its counts
// from the device and does nothing once the rounds have stopped, so rounds can be enqueued
// without reading anything back in between.
#pragma once

#include "commit.cuh"
#include "gpu/evaluate.hpp"
#include "hash.cuh"
#include "internal.cuh"
#include "selection.cuh"

namespace aig::gpu::detail {

// Why the enqueued rounds stopped. Zero while they run.
inline constexpr std::uint32_t kStopDone = 1;     // the loop of rounds is finished
inline constexpr std::uint32_t kStopHost = 2;     // the host must act before the round goes on
inline constexpr std::uint32_t kStopRestart = 4;  // the winners do not fit the node slots
inline constexpr std::uint32_t kStopBroken = 8;   // a capacity or a chain bound was exceeded

class Followup {
 public:
  Followup() = default;
  Followup(const Followup&) = delete;
  Followup& operator=(const Followup&) = delete;
  ~Followup();
  // The fanin arrays are consecutive in the graph's node allocation. They are edited
  // in place up to `capacity`. `hash` holds exactly the graph's ANDs, and `analysis`
  // holds its fanout counts and exact levels. For a single round, deferred_index
  // can be borrowed after selection if the enqueued sweeps leave work. It must
  // remain available through finish(). A restart begins a new round set.
  Status begin(Lit* fanin0, Lit* fanin1, Lit* pos, AigView graph, std::uint32_t capacity,
               AnalysisView analysis, const std::uint32_t* info, HashView hash,
               WordBuffer* deferred_index = nullptr);

  // Enqueues the start of a round and its frontier: the roots whose best candidate can
  // differ from the last evaluation go to the list and their count to active_count().
  // An empty list ends the rounds. A list longer than `device_roots` stops for the host.
  Status enqueue_frontier(std::uint32_t device_roots, cudaStream_t stream);
  // Marks the listed roots where the evaluation found a candidate, so the next frontier
  // lists them again.
  Status enqueue_carry_found(cudaStream_t stream);
  // Enqueues the rest of the round once the evaluation has selected the winners counted at
  // `winners`: the node demand check, the commit and the round summary, which ends the
  // rounds unless the AND count fell. `sweeps` bounds the waves that move users; work left
  // after them stops the round for finish_commit().
  // Records name old nodes below `local_base` and their own ANDs from it on.
  Status enqueue_commit(const ReplacementRecord* records, const std::uint32_t* winners,
                        NodeId local_base, unsigned sweeps, cudaStream_t stream);
  // Reads the counters back.
  Status sync(cudaStream_t stream);
  // The stop word as the last listed round left it, read without a sync. Rounds enqueued
  // behind a stop do nothing, so the host stops enqueuing once it sees one.
  bool posted_stop() const { return *static_cast<volatile const std::uint32_t*>(posted_) != 0; }
  // Waits until at most `behind` enqueued frontiers are still to be listed, or a stop is
  // posted, so the host does not enqueue far past a stop it cannot see yet.
  Status wait_listed(std::uint32_t behind, cudaStream_t stream) const;
  // Finishes the moves, removals and summary of a round stopped for its sweeps. The
  // winner count is the one the commit kept on the device.
  Status finish_commit(cudaStream_t stream);
  // Clears a stop the host has handled, so enqueued kernels run again.
  Status resume(cudaStream_t stream);

  // Writes the graph in topological ID order without holes. With `info`, the roots listed
  // by the last frontier are carried over as kInfoCarry, with room for their
  // pending replacements. The AND reference counts in the new order borrow the
  // rounds' storage until the next begin() or discard(), and so do the keys the ANDs are
  // sorted by, which rise along every edge.
  Status finish(WordBuffer& scratch, WordBuffer& output, AigView& view, WordBuffer* info,
                const std::uint32_t*& and_uses, const std::uint32_t*& and_key);
  Status discard();

  // The graph and the roots of the current round. With a device count the evaluation reads
  // the number of roots from the device.
  FollowupInput input() const;
  const std::uint32_t* active_count() const;
  const std::uint32_t* stop_flag() const;
  std::uint32_t active() const { return active_; }
  std::uint32_t stopped() const { return stop_; }
  bool sweeping() const { return sweeping_; }
  bool hash_full() const { return hash_full_; }
  // The rounds stopped after a frontier for an evaluation by the host.
  bool host_evaluate() const { return host_evaluate_; }
  bool edited() const { return edited_; }
  std::uint32_t grid() const { return grid_; }
  std::uint32_t ands() const { return live_ands_; }
  // Rebuilds the hash without the keys of removed nodes.
  Status make_room(cudaStream_t stream);
  std::size_t bytes() const { return words_.bytes(); }

  // Edges that end at a removed node or do not fall in level. A test reads this.
  Status broken_edges(std::uint32_t& edges) const;

  struct Counts {
    std::uint32_t rounds = 0, committed = 0, dropped = 0, created = 0, removed = 0;
  };
  const Counts& counts() const { return counts_; }

  struct View;

 private:
  View view() const;
  std::size_t index_edges() const { return index_edges_; }
  Status build_users(cudaStream_t stream, const std::uint32_t* initial_fanout);
  Status enqueue_sweep(unsigned wave, cudaStream_t stream);
  Status enqueue_remove(const std::uint32_t* winners, cudaStream_t stream);

  mutable WordBuffer words_;
  // The index and scan share words_ or a deferred, single-round workspace.
  WordBuffer* deferred_index_ = nullptr;
  std::uint32_t* index_base() const {
    return deferred_index_ ? deferred_index_->data() : words_.data();
  }
  std::size_t index_offset_ = 0, index_words_ = 0, scan_offset_ = 0, scan_bytes_ = 0;
  Lit* fanin0_ = nullptr;
  Lit* fanin1_ = nullptr;
  Lit* pos_ = nullptr;
  HashView hash_{};
  const std::uint32_t* depth_ = nullptr;
  NodeId first_and_ = 0;
  std::uint32_t po_count_ = 0, capacity_ = 0, count_ = 0, live_ands_ = 0;
  std::uint32_t active_ = 0, stop_ = 0;
  std::uint64_t need_ = 0;  // AND slots requested by the selected records
  std::uint32_t indexed_ = 0;  // nodes the base of the users index covers
  std::uint32_t pool_ = 0;     // users that can be added after the index is built
  std::size_t index_edges_ = 0;  // users in the base of the index
  std::uint32_t grid_ = 0;     // blocks of the list kernels
  unsigned wave_ = 0;          // sweep waves enqueued in the current round
  bool edited_ = false, first_ = true, sweeping_ = false, hash_full_ = false;
  bool host_evaluate_ = false;
  // Mapped host words the listing kernel writes: the stop word, then the listings so far.
  std::uint32_t* posted_ = nullptr;
  std::uint32_t listings_ = 0;  // frontiers enqueued since begin()
  Counts counts_;
};

}  // namespace aig::gpu::detail
