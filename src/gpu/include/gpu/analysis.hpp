// Device-resident analysis for a topological combinational AIG.
#pragma once

#include <utility>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "analysis/analysis.hpp"

namespace aig::gpu {

using Status = std::expected<void, std::string>;

struct AigView {
  const Lit* fanin0 = nullptr;
  const Lit* fanin1 = nullptr;
  const Lit* pos = nullptr;
  std::uint32_t node_count = 0;
  std::uint32_t first_and = 0;
  std::uint32_t po_count = 0;
};

struct AnalysisView {
  const std::uint32_t* fanout = nullptr;
  const std::uint32_t* level = nullptr;
  const std::uint32_t* rev_level = nullptr;
  const std::uint32_t* depth = nullptr;
  std::uint32_t node_count = 0;
};

struct CutView {
  // Slot 0 is implicit. Plane p represents logical slot p + 1.
  // Plane-major: (p * kMaxCutLeaves + leaf) * node_count + node.
  const NodeId* leaves = nullptr;
  // Plane-major: p * node_count + node. Bits 0..15: truth,
  // 16..25: value, 26..28: size. Slots at or above count[node] are undefined.
  const std::uint32_t* metadata = nullptr;
  // Counts include the implicit slot.
  const std::uint32_t* count = nullptr;
  std::uint32_t node_count = 0;
};

namespace detail {

class WordBuffer {
 public:
  WordBuffer() = default;
  ~WordBuffer();
  WordBuffer(const WordBuffer&) = delete;
  WordBuffer& operator=(const WordBuffer&) = delete;

  Status reserve(std::size_t words);
  // The previous contents are already unused. Free them before growing so the two
  // regions do not coexist. A sufficient capacity is kept. Releasing waits for the
  // whole device, so the caller's stream does not matter.
  Status reserve_released(std::size_t words);
  Status discard();
  void swap(WordBuffer& other) {
    std::swap(data_, other.data_);
    std::swap(capacity_, other.capacity_);
  }
  std::uint32_t* data() { return data_; }
  std::size_t bytes() const { return capacity_ * sizeof(std::uint32_t); }

 private:
  std::uint32_t* data_ = nullptr;
  std::size_t capacity_ = 0;
};

}  // namespace detail

enum class CutSeedPeriod { none, one, four, five, sixteen };

// How the resident analysis finds levels. `measured` walks ID tiles and
// switches to ranking when that walk stalls on a narrow frontier. `ranked`
// skips the walk. Both are exact on every graph.
enum class ResidentLevels { measured, ranked };

// Device arrays with one word per node of the graph being analyzed.
// Its AND IDs are sorted by a key that rises along every edge, so the ANDs of one key do
// not depend on each other.
struct RankSeed {
  const std::uint32_t* and_key = nullptr;  // one word per AND
  bool exact = false;                      // the keys are the levels
};

class DeviceAig;
class DeviceAnalysis;
class DeviceCutSet;
class CandidateEvaluator;

namespace detail {
Result<void> upload_checked(const Aig&, DeviceAig&, cudaStream_t);
}

// Views borrow device storage until the owner is overwritten or destroyed.
// Use one device and order uses of each owner on the same stream, or insert
// dependencies explicitly. Owners retain their allocations for repeated calls.
class DeviceAig {
 public:
  AigView view() const { return view_; }
  std::uint32_t depth() const { return depth_; }
  std::size_t bytes() const { return storage_.bytes() + schedule_.bytes() + schedule_scan_.bytes(); }

 private:
  friend Status upload(const Aig&, DeviceAig&, cudaStream_t);
  friend Status upload_resident(const Aig&, DeviceAig&, cudaStream_t);
  friend Result<void> detail::upload_checked(const Aig&, DeviceAig&, cudaStream_t);
  friend Status analyze(const DeviceAig&, DeviceAnalysis&, cudaStream_t);
  friend Status analyze_resident(const DeviceAig&, DeviceAnalysis&, cudaStream_t, ResidentLevels,
                                 const RankSeed*);
  friend Status prepare_schedule(DeviceAig&, const DeviceAnalysis&, cudaStream_t, bool);
  friend Status upload_analysis(const DeviceAig&, const Analysis&, DeviceAnalysis&,
                                cudaStream_t);
  friend Status enumerate_cuts(const DeviceAig&, const DeviceAnalysis&, DeviceCutSet&,
                               cudaStream_t);
  friend Status enumerate_resident(const DeviceAig&, const DeviceAnalysis&, DeviceCutSet&,
                                   cudaStream_t, CutSeedPeriod, const std::uint8_t*);
  friend Status upload_cuts(const DeviceAig&, const CutSet&, DeviceCutSet&, cudaStream_t);

  friend class CandidateEvaluator;
  friend class RewriteEngine;

  void set_resident(AigView view, std::uint32_t depth);

  detail::WordBuffer storage_;
  detail::WordBuffer schedule_, schedule_scan_;
  AigView view_;
  std::uint32_t depth_ = 0;
  const NodeId* and_by_level_ = nullptr;
  const std::uint32_t* device_level_begin_ = nullptr;
  std::vector<std::uint32_t> level_begin_;
  std::uint64_t revision_ = 0;
};

class DeviceAnalysis {
 public:
  AnalysisView view() const { return view_; }
  std::size_t bytes() const { return storage_.bytes() + rank_scratch_.bytes(); }
  // True when the level traversal stalled and the levels were ranked instead.
  bool ranked() const { return ranked_revision_ != 0 && ranked_revision_ == revision_; }

 private:
  friend Status analyze(const DeviceAig&, DeviceAnalysis&, cudaStream_t);
  friend Status analyze_resident(const DeviceAig&, DeviceAnalysis&, cudaStream_t, ResidentLevels,
                                 const RankSeed*);
  friend Status prepare_schedule(DeviceAig&, const DeviceAnalysis&, cudaStream_t, bool);
  friend Status upload_analysis(const DeviceAig&, const Analysis&, DeviceAnalysis&,
                                cudaStream_t);
  friend Status enumerate_cuts(const DeviceAig&, const DeviceAnalysis&, DeviceCutSet&,
                               cudaStream_t);
  friend Status enumerate_resident(const DeviceAig&, const DeviceAnalysis&, DeviceCutSet&,
                                   cudaStream_t, CutSeedPeriod, const std::uint8_t*);

  friend class CandidateEvaluator;
  friend class RewriteEngine;

  detail::WordBuffer storage_;
  // A follow-up needs only fanout, level and depth. Keep the partial view
  // local to that pass. Only a complete analysis gets a snapshot revision.
  // Compaction supplies the exact counts of AND references in the new ID order.
  Status start_resident(AigView graph, cudaStream_t stream, ResidentLevels levels,
                        const RankSeed* seed, AnalysisView* followup, bool& ranked,
                        const std::uint32_t* and_uses = nullptr);
  Status finish_reverse(AigView graph, cudaStream_t stream, bool& ranked);

  void publish(std::uint64_t revision, bool ranked) {
    revision_ = revision;
    ranked_revision_ = ranked ? revision : 0;
  }

  // Links for ranking, allocated the first time levels are ranked.
  detail::WordBuffer rank_scratch_;
  AnalysisView view_;
  std::uint64_t revision_ = 0;
  std::uint64_t ranked_revision_ = 0;  // the snapshot whose levels were ranked
};

class DeviceCutSet {
 public:
  CutView view() const { return view_; }
  std::size_t bytes() const { return storage_.bytes(); }

 private:
  friend Status enumerate_cuts(const DeviceAig&, const DeviceAnalysis&, DeviceCutSet&,
                               cudaStream_t);
  friend Status enumerate_resident(const DeviceAig&, const DeviceAnalysis&, DeviceCutSet&,
                                   cudaStream_t, CutSeedPeriod, const std::uint8_t*);
  friend Status upload_cuts(const DeviceAig&, const CutSet&, DeviceCutSet&, cudaStream_t);

  friend class RewriteEngine;
  friend class CandidateEvaluator;

  detail::WordBuffer storage_;
  std::vector<std::uint32_t> staging_;
  CutView view_;
  std::uint64_t revision_ = 0;
};

// Upload builds the level schedule on the host and waits for the copies.
Status upload(const Aig& g, DeviceAig& out, cudaStream_t stream = nullptr);
// Copies the arrays as they are, then checks the node order and measures the depth on
// the device. A graph that check_topological rejects is rejected with the same message.
Status upload_resident(const Aig& g, DeviceAig& out, cudaStream_t stream = nullptr);

// Enqueue kernels on stream. Synchronize the stream to check execution errors.
Status analyze(const DeviceAig& g, DeviceAnalysis& out, cudaStream_t stream = nullptr);
Status enumerate_cuts(const DeviceAig& g, const DeviceAnalysis& a, DeviceCutSet& out,
                      cudaStream_t stream = nullptr);

// Traverse the resident graph in topological ID order without a level schedule.
// A seed comes from the commit that built the graph and selects ranking.
Status analyze_resident(const DeviceAig& g, DeviceAnalysis& out, cudaStream_t stream = nullptr,
                        ResidentLevels levels = ResidentLevels::measured,
                        const RankSeed* seed = nullptr);
// Seeded enumeration publishes independent cuts on periodic levels before
// merging the remaining nodes in topological ID order. A device mask with
// one byte per node may restrict four-layer seeded enumeration. Include all
// non-seed fanins needed by requested roots, stopping at seed nodes.
Status enumerate_resident(const DeviceAig& g, const DeviceAnalysis& a, DeviceCutSet& out,
                          cudaStream_t stream = nullptr, CutSeedPeriod seeds = CutSeedPeriod::none,
                          const std::uint8_t* required = nullptr);

// Top-down cuts of the listed roots only. The table follows the list: cut slot p of the
// root at list position i is the packed cut i * (kMaxCutsPerNode - 1) + p, and count[i]
// includes the implicit slot. The graph may hold removed nodes away from the roots.
Status enumerate_listed(AigView graph, const std::uint32_t* fanout, const NodeId* roots,
                        std::uint32_t count, detail::WordBuffer& storage, CutView& out,
                        cudaStream_t stream = nullptr);
// The same with the root count on the device, into storage that holds `capacity` roots
// (listed_cut_words of it). Nothing is read back or allocated.
Status enumerate_listed_device(AigView graph, const std::uint32_t* fanout, const NodeId* roots,
                               const std::uint32_t* listed, std::uint32_t capacity,
                               std::uint32_t* storage, CutView& out, std::uint32_t grid,
                               cudaStream_t stream = nullptr);
std::size_t listed_cut_words(std::uint32_t roots);

// Build a level schedule for a canonical resident graph. Only the per-level
// offsets are read back, so scheduled cut kernels can launch from the host.
// Callers that only need layer widths can skip allocation and scattering of the node order.
Status prepare_schedule(DeviceAig& g, const DeviceAnalysis& a, cudaStream_t stream = nullptr,
                        bool build_order = true);

// Uploads host analysis for the same graph snapshot and waits for the copies.
Status upload_analysis(const DeviceAig& g, const Analysis& analysis, DeviceAnalysis& out,
                       cudaStream_t stream = nullptr);

// Uploads host-enumerated cuts of the same graph snapshot and waits for the copy.
Status upload_cuts(const DeviceAig& g, const CutSet& cuts, DeviceCutSet& out,
                   cudaStream_t stream = nullptr);

namespace detail {
// Test entry for the ranking kernels: exact levels of a graph whose IDs need
// not be topological. A cycle or an out-of-range fanin clears acyclic.
Status rank_unordered(std::span<const Lit> fanin0, std::span<const Lit> fanin1, NodeId first_and,
                      std::vector<std::uint32_t>& level, bool& acyclic);
}  // namespace detail

// Explicit, synchronous readback for host callers and correctness tests.
Status download(const DeviceAnalysis& a, Analysis& out, cudaStream_t stream = nullptr);
Status download(const DeviceCutSet& cuts, CutSet& out, cudaStream_t stream = nullptr);

}  // namespace aig::gpu
