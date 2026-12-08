// AIG structure-of-arrays representation shared by every module.
//
// Node layout (invariant of a "topological" Aig):
//   node 0                      constant false
//   nodes 1 .. num_pis          primary inputs, in PI order
//   nodes num_pis+1 .. N-1      AND nodes; both fanins refer to smaller IDs
// A literal is (node_id << 1) | complement, so literal 0 is false and 1 true.
#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

namespace aig {

using Lit = std::uint32_t;
using NodeId = std::uint32_t;

inline constexpr Lit kLitFalse = 0;
inline constexpr Lit kLitTrue = 1;
// Largest node ID whose literals still fit in 32 bits.
inline constexpr NodeId kMaxNodeId = 0x7fffffffu;
// Sentinel for "no literal"; never a valid literal of a graph (its node ID
// would be kMaxNodeId, and node counts are capped below that).
inline constexpr Lit kLitInvalid = 0xffffffffu;

constexpr Lit make_lit(NodeId id, bool complement = false) noexcept {
  return (id << 1) | static_cast<Lit>(complement);
}
constexpr NodeId lit_id(Lit lit) noexcept { return lit >> 1; }
constexpr bool lit_is_complement(Lit lit) noexcept { return (lit & 1u) != 0; }
constexpr Lit lit_not(Lit lit) noexcept { return lit ^ 1u; }
constexpr Lit lit_not_cond(Lit lit, bool c) noexcept {
  return lit ^ static_cast<Lit>(c);
}
constexpr Lit lit_regular(Lit lit) noexcept { return lit & ~1u; }

enum class ErrorCode : std::uint8_t {
  kIo,                  // file cannot be opened, read or written
  kFormat,              // malformed AIGER text or binary data
  kUnsupported,         // latches or AIGER 1.9 B/C/J/F sections
  kLimit,               // count does not fit or exceeds a resource limit
  kInvalidGraph,        // Aig violates its structural invariants
  kInvalidReplacement,  // replacement description is malformed
};

struct Error {
  ErrorCode code;
  std::string message;
};

template <class T>
using Result = std::expected<T, Error>;

// Combinational AIG. fanin0/fanin1 are indexed by node ID and have
// num_nodes() entries; entries of the constant and PIs are 0.
struct Aig {
  std::uint32_t num_pis = 0;
  std::vector<Lit> fanin0{0};
  std::vector<Lit> fanin1{0};
  std::vector<Lit> pos;  // ordered outputs; may repeat or be constant

  // Empty graph with `pis` inputs and no ANDs or outputs.
  // Requires pis < kMaxNodeId.
  static Aig with_inputs(std::uint32_t pis);

  std::uint32_t num_nodes() const noexcept {
    return static_cast<std::uint32_t>(fanin0.size());
  }
  std::uint32_t num_ands() const noexcept {
    const std::uint32_t nodes = num_nodes();
    return nodes > num_pis ? nodes - 1 - num_pis : 0;
  }
  std::uint32_t num_pos() const noexcept {
    return static_cast<std::uint32_t>(pos.size());
  }
  NodeId first_and() const noexcept { return num_pis + 1; }
  bool is_const(NodeId id) const noexcept { return id == 0; }
  bool is_pi(NodeId id) const noexcept { return id >= 1 && id <= num_pis; }
  bool is_and(NodeId id) const noexcept {
    return id > num_pis && id < num_nodes();
  }
  Lit pi_lit(std::uint32_t index) const noexcept { return make_lit(index + 1); }

  // Appends an AND without simplification or hashing; returns its literal.
  // The caller keeps the graph topological (fanins below the new ID).
  Lit add_and(Lit a, Lit b);
  void add_po(Lit lit) { pos.push_back(lit); }

  friend bool operator==(const Aig&, const Aig&) = default;
};

// Checks the topological invariant above: sizes agree, node count fits,
// every AND fanin refers to a smaller ID and every PO to an existing node.
Result<void> check_topological(const Aig& g);
// The part of check_topological that reads no node: the array sizes and the
// node and input counts.
Result<void> check_shape(const Aig& g);

// Additionally checks the canonical form produced by canonicalize():
// fanin0 < fanin1, no constant / equal / complementary fanins, no two ANDs
// with the same fanin pair, and every AND reachable from a PO.
Result<void> check_canonical(const Aig& g);

// Logic level per node (constant and PIs are 0). Requires a topological Aig.
std::vector<std::uint32_t> compute_levels(const Aig& g);
// Largest level over PO-referenced nodes (0 when there are no POs).
// Requires a topological Aig.
std::uint32_t depth(const Aig& g);

}  // namespace aig
