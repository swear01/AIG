#include "aig/aig.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <format>
#include <unordered_set>
#include <utility>

namespace aig {

namespace {

Error graph_error(std::string message) {
  return Error{ErrorCode::kInvalidGraph, std::move(message)};
}

}  // namespace

// Requires pis < kMaxNodeId.
Aig Aig::with_inputs(std::uint32_t pis) {
  Aig g;
  g.num_pis = pis;
  g.fanin0.assign(std::size_t{pis} + 1, 0);
  g.fanin1.assign(std::size_t{pis} + 1, 0);
  return g;
}

Lit Aig::add_and(Lit a, Lit b) {
  const NodeId id = num_nodes();
  assert(id < kMaxNodeId);
  fanin0.push_back(a);
  fanin1.push_back(b);
  return make_lit(id);
}

Result<void> check_shape(const Aig& g) {
  if (g.fanin0.size() != g.fanin1.size()) {
    return std::unexpected(graph_error("fanin arrays differ in length"));
  }
  if (g.fanin0.empty()) {
    return std::unexpected(graph_error("missing constant node"));
  }
  if (g.fanin0.size() > std::size_t{kMaxNodeId}) {
    return std::unexpected(Error{ErrorCode::kLimit, "too many nodes"});
  }
  if (std::size_t{g.num_pis} + 1 > g.fanin0.size()) {
    return std::unexpected(graph_error("fewer nodes than inputs"));
  }
  return {};
}

Result<void> check_topological(const Aig& g) {
  if (auto ok = check_shape(g); !ok) return ok;
  for (NodeId id = 0; id <= g.num_pis; ++id) {
    if (g.fanin0[id] != 0 || g.fanin1[id] != 0) {
      return std::unexpected(
          graph_error(std::format("non-AND node {} has fanins", id)));
    }
  }
  for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) {
    if (lit_id(g.fanin0[id]) >= id || lit_id(g.fanin1[id]) >= id) {
      return std::unexpected(graph_error(
          std::format("AND {} has a fanin that is not below it", id)));
    }
  }
  for (std::size_t i = 0; i < g.pos.size(); ++i) {
    if (lit_id(g.pos[i]) >= g.num_nodes()) {
      return std::unexpected(graph_error(
          std::format("PO {} refers to missing node {}", i, lit_id(g.pos[i]))));
    }
  }
  return {};
}

Result<void> check_canonical(const Aig& g) {
  if (auto ok = check_topological(g); !ok) return ok;
  std::unordered_set<std::uint64_t> seen;
  seen.reserve(g.num_ands());
  for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) {
    const Lit a = g.fanin0[id];
    const Lit b = g.fanin1[id];
    if (a >= b) {
      return std::unexpected(
          graph_error(std::format("AND {} fanins not strictly ordered", id)));
    }
    if (lit_id(a) == 0 || lit_id(a) == lit_id(b)) {
      return std::unexpected(
          graph_error(std::format("AND {} is trivially simplifiable", id)));
    }
    if (!seen.insert((std::uint64_t{a} << 32) | b).second) {
      return std::unexpected(
          graph_error(std::format("AND {} duplicates an earlier AND", id)));
    }
  }
  std::vector<char> live(g.num_nodes(), 0);
  for (Lit po : g.pos) live[lit_id(po)] = 1;
  for (NodeId id = g.num_nodes(); id-- > g.first_and();) {
    if (!live[id]) {
      return std::unexpected(
          graph_error(std::format("AND {} is not reachable from a PO", id)));
    }
    live[lit_id(g.fanin0[id])] = 1;
    live[lit_id(g.fanin1[id])] = 1;
  }
  return {};
}

std::vector<std::uint32_t> compute_levels(const Aig& g) {
  std::vector<std::uint32_t> level(g.num_nodes(), 0);
  for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) {
    level[id] = 1 + std::max(level[lit_id(g.fanin0[id])],
                             level[lit_id(g.fanin1[id])]);
  }
  return level;
}

std::uint32_t depth(const Aig& g) {
  const auto level = compute_levels(g);
  std::uint32_t d = 0;
  for (Lit po : g.pos) d = std::max(d, level[lit_id(po)]);
  return d;
}

}  // namespace aig
