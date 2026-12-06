// Canonical order (docs/architecture.md, "規範順序").
//
// Mirrors ABC `Gia_ManRehash(p, 0)` followed by `Gia_ManCleanup`: nodes are
// built once in a dependency order, each AND gets its fanins remapped
// (smaller literal first), is simplified for x&0, x&1, x&x, x&!x and then
// looked up in a structural hash where the earlier node wins. Nodes
// reachable from the POs then receive consecutive IDs in build order.
//
// Build order: old nodes in ID order; a replaced root builds its new AND
// nodes just before itself. A replacement may reuse any old node outside the
// root's own cone, whatever its ID: if that node is above the root it (and
// what it needs) is built on demand first. If replacements depend on each
// other in a cycle, one replaced root on the cycle is dropped (kept as it
// was) and dropped() counts them.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "aig/aig.hpp"

namespace aig {

// Reference inside a replacement description: an old-graph literal (const,
// boundary input or reused old node, by old ID) or a local AND of the same
// replacement, either possibly complemented. Packed as
// (index << 2) | (local << 1) | complement.
class RepRef {
 public:
  constexpr RepRef() = default;
  // `lit`'s node ID and `index` must be < 2^30 to fit the packed field.
  static constexpr RepRef old_lit(Lit lit) {
    return RepRef((lit_id(lit) << 2) | (lit & 1u));
  }
  // `index` must be < 2^30.
  static constexpr RepRef local(std::uint32_t index, bool complement = false) {
    return RepRef((index << 2) | 2u | static_cast<std::uint32_t>(complement));
  }
  constexpr bool is_local() const { return (raw_ & 2u) != 0; }
  constexpr bool is_complement() const { return (raw_ & 1u) != 0; }
  // Old node ID or local AND index.
  constexpr std::uint32_t index() const { return raw_ >> 2; }
  constexpr RepRef operator!() const { return RepRef(raw_ ^ 1u); }
  constexpr std::uint32_t raw() const { return raw_; }
  friend constexpr bool operator==(RepRef, RepRef) = default;

 private:
  constexpr explicit RepRef(std::uint32_t raw) : raw_(raw) {}
  std::uint32_t raw_ = 0;
};

// One accepted candidate ("替換描述"): roots[i] is re-expressed as outputs[i]
// over a topologically ordered list of local two-input ANDs. Local ANDs may
// only reference earlier local ANDs. Old nodes (leaves and reused nodes) may
// have any ID but must not be a root of the same replacement; they must not
// depend on the root through nodes the replacement keeps (a reused node
// outside the root's MFFC never does). A reused old node that is itself the
// root of another replacement follows that root's new output.
struct Replacement {
  std::vector<NodeId> roots;
  std::vector<std::array<RepRef, 2>> ands;
  std::vector<RepRef> outputs;  // same length as roots
};

// Reusable canonicalizer; keeps its work buffers between runs.
class Canonicalizer {
 public:
  // Full rehash of `g` with `replacements` applied. `g` must be topological
  // with PIs at 1..num_pis (check_topological). The result satisfies
  // check_canonical and running it again without replacements is identity.
  Result<Aig> run(const Aig& g, std::span<const Replacement> replacements = {});

  // Rebuild from borrowed descriptions, for callers that select from a batch.
  Result<Aig> run_selected(
      const Aig& g, std::span<const std::reference_wrapper<const Replacement>> replacements);

  // Consuming variant without replacements: releases the input's fanin
  // arrays as soon as they are scanned, so the peak is lower than run().
  Result<Aig> run_consuming(Aig&& g);

  // Streaming build of a topological graph without replacements: call
  // begin_stream, then stream_and(a, b) once per AND in ID order (fanins are
  // literals of earlier nodes; the caller guarantees that), then
  // finish_stream with the POs. Equivalent to run() on the graph built from
  // the same calls, without materialising it.
  void begin_stream(std::uint32_t num_pis, std::uint32_t num_ands);
  void stream_and(Lit a, Lit b);
  Result<Aig> finish_stream(std::uint32_t num_pis, std::span<const Lit> pos);

  // One-shot use: skip old_to_new() and free work buffers before returning.
  void keep_old_to_new(bool keep) { track_map_ = keep; }

  // After a successful run: literal in the result for every node of the
  // input graph, or kLitInvalid when the node did not survive cleanup.
  std::span<const Lit> old_to_new() const { return old_to_new_; }

  // Replaced roots dropped by the last run because they closed a dependency
  // cycle with other replacements; they keep the old structure. Empty when
  // the run failed.
  std::span<const NodeId> dropped_roots() const { return dropped_roots_; }
  std::uint32_t dropped() const { return static_cast<std::uint32_t>(dropped_roots_.size()); }

 private:
  using Replacements = std::span<const std::reference_wrapper<const Replacement>>;
  Result<void> validate(const Aig& g, Replacements reps);
  Lit hash_and(Lit a, Lit b);
  void hash_reset(std::size_t expected);
  Lit resolve(RepRef ref, std::span<const Lit> local) const;
  void scan(const Aig& g, Replacements reps);
  Result<Aig> finish(std::uint32_t num_pis, std::span<const Lit> pos, NodeId n);
  void build_deps(const Aig& g, Replacements reps, NodeId start);

  // Temporary graph in key order; IDs are compacted at the end.
  std::vector<Lit> tmp0_, tmp1_;
  std::vector<Lit> old_map_;            // old node -> temporary literal
  std::vector<Lit> old_to_new_;         // old node -> final literal
  std::vector<std::uint32_t> root_of_;  // old node -> replacement index or ~0
  std::vector<std::uint32_t> root_out_; // old node -> output index in its rep
  std::vector<std::uint32_t> local_base_;  // rep -> offset in local_lit_
  std::vector<char> rep_fast_;          // single root, reads only old nodes below it
  struct Frame {
    std::uint32_t id;   // old node ID, or local index when is_local
    std::uint32_t rep;  // replacement of a local AND
    bool is_local;
    bool expanded;      // dependencies pushed; on the current DFS path
  };
  std::vector<Frame> frames_;
  std::vector<NodeId> dropped_roots_;
  std::vector<Lit> local_lit_;          // flattened (rep, local) -> tmp lit
  std::vector<std::uint32_t> table_;
  std::size_t table_mask_ = 0;
  NodeId first_and_ = 0;
  NodeId stream_next_ = 0;
  bool track_map_ = true;
  std::vector<NodeId> new_id_;
};

// Convenience wrapper around a temporary Canonicalizer.
Result<Aig> canonicalize(const Aig& g,
                         std::span<const Replacement> replacements = {});
// Same without replacements, consuming `g` to keep the peak memory low.
Result<Aig> canonicalize(Aig&& g);

}  // namespace aig
