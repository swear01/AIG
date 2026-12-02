// Canonical order (docs/architecture.md, "規範順序").
//
// Mirrors ABC `Gia_ManRehash(p, 0)` followed by `Gia_ManCleanup`: nodes are
// scanned once in key order, each AND gets its fanins remapped (smaller
// literal first), is simplified for x&0, x&1, x&x, x&!x and then looked up
// in a structural hash where the earlier key wins. Nodes reachable from the
// POs then receive consecutive IDs in key order.
//
// Keys: an old node's key is its ID. Each replacement's new AND is inserted
// right before the earliest root whose new output cone uses it, in the order
// of the replacement list and then of the local AND list.
#pragma once

#include <array>
#include <cstdint>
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
// only reference earlier local ANDs. Every old node in the output cone of a
// root (leaves and reused nodes, including a root that outputs an old node
// directly) must have an ID smaller than that root. A reused old node that is
// itself the root of another replacement follows that root's new output.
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

  // After a successful run: literal in the result for every node of the
  // input graph, or kLitInvalid when the node did not survive cleanup.
  std::span<const Lit> old_to_new() const { return old_to_new_; }

 private:
  Result<void> validate(const Aig& g, std::span<const Replacement> reps);
  Lit hash_and(Lit a, Lit b);
  void hash_reset(std::size_t expected);
  Lit resolve(RepRef ref, std::span<const Lit> local) const;

  // Temporary graph in key order; IDs are compacted at the end.
  std::vector<Lit> tmp0_, tmp1_;
  std::vector<Lit> old_map_;            // old node -> temporary literal
  std::vector<Lit> old_to_new_;         // old node -> final literal
  std::vector<std::uint32_t> root_of_;  // old node -> replacement index or ~0
  std::vector<std::uint32_t> root_out_; // old node -> output index in its rep
  std::vector<NodeId> local_key_;       // flattened (rep, local) -> first root
  std::vector<std::uint32_t> local_base_;  // rep -> offset in local_key_
  std::vector<std::array<std::uint32_t, 3>> emit_;  // (root, rep, local)
  std::vector<Lit> local_lit_;          // flattened (rep, local) -> tmp lit
  std::vector<std::uint64_t> table_keys_;
  std::vector<Lit> table_vals_;
  std::uint64_t table_mask_ = 0;
  std::vector<NodeId> new_id_;
};

// Convenience wrapper around a temporary Canonicalizer.
Result<Aig> canonicalize(const Aig& g,
                         std::span<const Replacement> replacements = {});

}  // namespace aig
