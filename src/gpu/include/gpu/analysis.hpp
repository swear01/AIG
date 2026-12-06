// Device-resident analysis for a topological combinational AIG.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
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
  // The previous contents are already unused. Release them before growing so the
  // two regions do not coexist. An ordinary allocation is freed immediately. A
  // stream-ordered pool allocation is freed on the stream, then that stream is
  // synchronized before the replacement cudaMalloc. A sufficient capacity is kept.
  Status reserve_released(std::size_t words, cudaStream_t stream);
  // Scratch contents are dead on growth. Order reuse and release with its consumers.
  Status reserve_scratch(std::size_t words, cudaStream_t stream);
  Status discard(cudaStream_t stream = nullptr);
  std::uint32_t* data() { return data_; }
  std::size_t bytes() const { return capacity_ * sizeof(std::uint32_t); }

 private:
  std::uint32_t* data_ = nullptr;
  std::size_t capacity_ = 0;
  cudaMemPool_t pool_ = nullptr;
  bool stream_ordered_ = false;
};

}  // namespace detail

enum class CutSeedPeriod { none, one, four, five, sixteen };

class DeviceAnalysis;
class DeviceCutSet;
class CandidateEvaluator;

// Views borrow device storage until the owner is overwritten or destroyed.
// Use one device and order uses of each owner on the same stream, or insert
// dependencies explicitly. Owners retain their allocations for repeated calls.
class DeviceAig {
 public:
  AigView view() const { return view_; }
  std::uint32_t depth() const { return depth_; }
  std::size_t bytes() const { return storage_.bytes() + schedule_.bytes() + schedule_scan_.bytes(); }
  bool prefer_host_cuts() const;

 private:
  friend Status upload(const Aig&, DeviceAig&, cudaStream_t);
  friend Status upload_resident(const Aig&, DeviceAig&, cudaStream_t);
  friend Status analyze(const DeviceAig&, DeviceAnalysis&, cudaStream_t);
  friend Status analyze_resident(const DeviceAig&, DeviceAnalysis&, cudaStream_t);
  friend Status prepare_schedule(DeviceAig&, const DeviceAnalysis&, cudaStream_t);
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
  std::size_t bytes() const { return storage_.bytes(); }

 private:
  friend Status analyze(const DeviceAig&, DeviceAnalysis&, cudaStream_t);
  friend Status analyze_resident(const DeviceAig&, DeviceAnalysis&, cudaStream_t);
  friend Status prepare_schedule(DeviceAig&, const DeviceAnalysis&, cudaStream_t);
  friend Status upload_analysis(const DeviceAig&, const Analysis&, DeviceAnalysis&,
                                cudaStream_t);
  friend Status enumerate_cuts(const DeviceAig&, const DeviceAnalysis&, DeviceCutSet&,
                               cudaStream_t);
  friend Status enumerate_resident(const DeviceAig&, const DeviceAnalysis&, DeviceCutSet&,
                                   cudaStream_t, CutSeedPeriod, const std::uint8_t*);

  friend class CandidateEvaluator;
  friend class RewriteEngine;

  detail::WordBuffer storage_;
  Aig host_graph_;
  std::uint64_t host_revision_ = 0;
  Analysis host_analysis_;
  AnalysisView view_;
  std::uint64_t revision_ = 0;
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
Status upload_resident(const Aig& g, DeviceAig& out, cudaStream_t stream = nullptr);

// Enqueue kernels on stream. Synchronize the stream to check execution errors.
Status analyze(const DeviceAig& g, DeviceAnalysis& out, cudaStream_t stream = nullptr);
Status enumerate_cuts(const DeviceAig& g, const DeviceAnalysis& a, DeviceCutSet& out,
                      cudaStream_t stream = nullptr);

// Traverse the resident graph in topological ID order without a level schedule.
Status analyze_resident(const DeviceAig& g, DeviceAnalysis& out, cudaStream_t stream = nullptr);
// Seeded enumeration publishes independent cuts on periodic levels before
// merging the remaining nodes in topological ID order. A device mask with
// one byte per node may restrict four-layer seeded enumeration. Include all
// non-seed fanins needed by requested roots, stopping at seed nodes.
Status enumerate_resident(const DeviceAig& g, const DeviceAnalysis& a, DeviceCutSet& out,
                          cudaStream_t stream = nullptr, CutSeedPeriod seeds = CutSeedPeriod::none,
                          const std::uint8_t* required = nullptr);

// Build a level schedule for a canonical resident graph. Only the per-level
// offsets are read back, so scheduled cut kernels can launch from the host.
Status prepare_schedule(DeviceAig& g, const DeviceAnalysis& a, cudaStream_t stream = nullptr);

// Uploads host analysis for the same graph snapshot and waits for the copies.
Status upload_analysis(const DeviceAig& g, const Analysis& analysis, DeviceAnalysis& out,
                       cudaStream_t stream = nullptr);

// Uploads host-enumerated cuts of the same graph snapshot and waits for the copy.
Status upload_cuts(const DeviceAig& g, const CutSet& cuts, DeviceCutSet& out,
                   cudaStream_t stream = nullptr);

// Explicit, synchronous readback for host callers and correctness tests.
Status download(const DeviceAnalysis& a, Analysis& out, cudaStream_t stream = nullptr);
Status download(const DeviceCutSet& cuts, CutSet& out, cudaStream_t stream = nullptr);

}  // namespace aig::gpu
