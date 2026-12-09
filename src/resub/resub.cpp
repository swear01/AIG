#include "resub/resub.hpp"

#include <algorithm>
#include <array>
#include <exception>
#include <iterator>
#include <numeric>

#include "rewrite/commit.hpp"
#include "search_core.hpp"

namespace aig {
namespace {

constexpr std::uint32_t kRootsPerWorker = 1024;
constexpr std::size_t kCandidateBatch = 16;

// The reference counts include POs, but only ANDs participate in divisor
// discovery. Build a common read-only CSR index before starting the workers.
struct FanoutIndex {
  std::vector<std::uint32_t> begin;
  std::vector<NodeId> nodes;

  explicit FanoutIndex(const Aig& g) : begin(g.num_nodes() + 1) {
    const auto first = g.first_and(), end = g.num_nodes();
    for (NodeId n = first; n < end; ++n) {
      ++begin[lit_id(g.fanin0[n]) + 1];
      ++begin[lit_id(g.fanin1[n]) + 1];
    }
    std::partial_sum(begin.begin(), begin.end(), begin.begin());
    nodes.resize(begin.back());
    auto next = begin;
    for (NodeId n = first; n < end; ++n) {
      nodes[next[lit_id(g.fanin0[n])]++] = n;
      nodes[next[lit_id(g.fanin1[n])]++] = n;
    }
  }
};

Candidate materialize(NodeId root, NodeId node_count, const resub_detail::RootCandidate& rs) {
  Candidate result;
  result.root = root;
  result.gain = rs.gain;
  result.new_level = rs.new_level;
  // The fanout window of a don't-care replacement follows the MFFC, all above the root.
  // The side nodes its simulation read are protected.
  const auto zone = rs.own + rs.n_own + rs.n_zone;
  result.own.assign(rs.own, zone);
  result.exclusive_root = rs.n_zone != 0;
  result.prot.assign(rs.prot, rs.prot + rs.n_prot);
  if (rs.n_read != 0) {
    result.prot.insert(result.prot.end(), zone, zone + rs.n_read);
    std::sort(result.prot.begin(), result.prot.end());
    result.prot.erase(std::unique(result.prot.begin(), result.prot.end()), result.prot.end());
  }
  const auto ref = [node_count](Lit lit) {
    const auto n = lit_id(lit);
    return n < node_count ? RepRef::old_lit(lit) : RepRef::local(n - node_count, lit_is_complement(lit));
  };
  result.rep.roots.push_back(root);
  result.rep.outputs.push_back(ref(rs.output));
  for (std::uint32_t i = 0; i < rs.n_local; ++i) {
    result.rep.ands.push_back({ref(rs.ands[i][0]), ref(rs.ands[i][1])});
  }
  return result;
}

void evaluate_span(resub_detail::GraphView g, NodeId first, NodeId end,
                   std::uint32_t max_depth, const ResubSearchOptions& options,
                   std::vector<Candidate>& out) {
  std::array<resub_detail::RootCandidate, kCandidateBatch> pending;
  std::array<NodeId, kCandidateBatch> roots;
  for (auto root = first; root < end;) {
    std::size_t count = 0;
    for (; root < end && count < pending.size(); ++root) {
      if (resub_detail::search_root(g, root, max_depth, options, pending[count])) {
        roots[count++] = root;
      }
    }
    for (std::size_t i = 0; i < count; ++i) {
      out.push_back(materialize(roots[i], g.node_count, pending[i]));
    }
  }
}

void evaluate_resub(const Aig& g, const Analysis& a, std::uint32_t max_depth,
                    std::vector<Candidate>& out, CpuExecutor& cpu,
                    const ResubSearchOptions& options) {
  out.clear();
  const auto n_ands = g.num_ands();

  const FanoutIndex fanouts(g);
  const resub_detail::GraphView view{g.fanin0.data(), g.fanin1.data(), a.fanout.data(), a.level.data(),
                                    a.rev_level.data(), fanouts.begin.data(), fanouts.nodes.data(),
                                    g.first_and(), g.num_nodes()};
  const auto team = std::min(cpu.threads(), 1 + (n_ands - 1) / kRootsPerWorker);
  if (team == 1) {
    evaluate_span(view, g.first_and(), g.num_nodes(), max_depth, options, out);
    return;
  }

  struct Chunk {
    std::vector<Candidate> candidates;
    std::exception_ptr error;
  };
  std::vector<Chunk> chunks(team);
  cpu.for_each(0, team, 1, [&](std::uint32_t worker) {
    const auto width = n_ands / team, extra = n_ands % team;
    const auto first = g.first_and() + worker * width + std::min(worker, extra);
    const auto end = first + width + (worker < extra);
    auto& chunk = chunks[worker];
    try {
      evaluate_span(view, first, end, max_depth, options, chunk.candidates);
    } catch (...) {
      chunk.error = std::current_exception();
    }
  });
  std::size_t count = 0;
  for (const auto& chunk : chunks) {
    if (chunk.error) std::rethrow_exception(chunk.error);
    count += chunk.candidates.size();
  }
  out.reserve(count);
  for (auto& chunk : chunks) {
    out.insert(out.end(), std::make_move_iterator(chunk.candidates.begin()),
               std::make_move_iterator(chunk.candidates.end()));
  }
}

}  // namespace

Result<Aig> ResubEngine::round(const Aig& graph, std::uint32_t max_depth,
                              const ResubSearchOptions& options) {
  if (options.max_leaves < 4 || options.max_leaves > 12 || options.max_new_nodes > 2) {
    return std::unexpected(Error{ErrorCode::kUnsupported, "resub requires 4 <= K <= 12 and 0 <= N <= 2"});
  }
  if (graph.num_ands() == 0) return graph;
  if (graph.num_nodes() >= (1u << 30)) {
    return std::unexpected(Error{ErrorCode::kLimit, "resub replacement node IDs exceed the packed limit"});
  }
  analyze(graph, analysis_, cpu_, layers_);
  if (max_depth < analysis_.depth) {
    return std::unexpected(Error{ErrorCode::kInvalidGraph, "max depth is below the current depth"});
  }
  evaluate_resub(graph, analysis_, max_depth, candidates_, cpu_, options);
  if (candidates_.empty()) return graph;
  selector_.rounds(candidates_, graph.num_nodes(), winners_,
                   {.prefer_smaller_footprint = options.zero_gain}, nullptr, &cpu_);
  return commit(canon_, graph, candidates_, winners_, analysis_.level, max_depth, nullptr,
                analysis_.rev_level);
}

}  // namespace aig
