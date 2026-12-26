// Narrow, deep graphs: the GPU ranks levels and commits without an ID order.
// Every device step is replayed here by a sequential host reference.
//
// Extra arguments are pairs of an AIGER path and a depth bound; each graph
// then goes through the same checks as the built-in ones.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "aig/aiger.hpp"
#include "aig/canon.hpp"
#include "analysis/analysis.hpp"
#include "gpu/rewrite.hpp"
#include "selection.cuh"
#include "test_util.hpp"

namespace {

using namespace aig;
using gpu::ReplacementRecord;
using gpu::detail::CommitTrace;

constexpr Lit kWaiting = kLitInvalid;
constexpr Lit kParked = kLitInvalid - 1;
constexpr std::uint32_t kRejected = 2;
constexpr unsigned kRetryPrune = 1, kRetryBudget = 2;

bool check_gpu(const gpu::Status& result, const char* step) {
  if (result) return true;
  std::println(stderr, "{}: {}", step, result.error());
  ++test::g_failures;
  return false;
}

Lit naive_xor(Aig& g, Lit a, Lit b) {
  return lit_not(g.add_and(lit_not(g.add_and(a, lit_not(b))), lit_not(g.add_and(lit_not(a), b))));
}

Lit naive_or(Aig& g, Lit a, Lit b) { return lit_not(g.add_and(lit_not(a), lit_not(b))); }

Aig canonical(Aig&& g) {
  auto result = canonicalize(std::move(g));
  CHECK_OK(result);
  return result ? std::move(*result) : Aig{};
}

// One chain: every AND is alone on its level.
Aig single_chain(std::uint32_t length) {
  Aig g = Aig::with_inputs(3);
  Lit tail = g.pi_lit(0);
  for (std::uint32_t i = 0; i < length; ++i) tail = lit_not(g.add_and(tail, g.pi_lit(1 + i % 2)));
  g.add_po(tail);
  return canonical(std::move(g));
}

// A ripple adder with unshared majority carries. The critical path runs
// through nodes with two fanouts, and the redundant gates give rewrite work.
Aig ripple_ladder(std::uint32_t bits) {
  Aig g = Aig::with_inputs(2 * bits + 1);
  Lit carry = g.pi_lit(2 * bits);
  for (std::uint32_t i = 0; i < bits; ++i) {
    const Lit a = g.pi_lit(2 * i), b = g.pi_lit(2 * i + 1);
    g.add_po(naive_xor(g, naive_xor(g, a, b), carry));
    carry = naive_or(g, naive_or(g, g.add_and(a, b), g.add_and(a, carry)), g.add_and(b, carry));
  }
  g.add_po(carry);
  return canonical(std::move(g));
}

// Wide levels separated by long runs of levels one to three ANDs wide.
Aig narrow_runs(std::uint32_t stages, std::uint32_t width, std::uint32_t run) {
  Aig g = Aig::with_inputs(64);
  std::mt19937 random(7);
  Lit tail = g.pi_lit(0);
  for (std::uint32_t stage = 0; stage < stages; ++stage) {
    std::vector<Lit> wide(width);
    for (auto& lit : wide) {
      const Lit a = g.pi_lit(random() % 64), b = g.pi_lit(random() % 64), c = g.pi_lit(random() % 64);
      lit = naive_or(g, g.add_and(a, tail), naive_xor(g, g.add_and(a, b), g.add_and(a, c)));
    }
    for (std::uint32_t i = 0; i < run; ++i) {
      const Lit side = wide[random() % width];
      tail = i % 3 ? naive_xor(g, tail, side) : naive_or(g, g.add_and(tail, side), lit_not(side));
    }
    for (std::uint32_t i = 0; i < width; i += 64) g.add_po(wide[i]);
  }
  g.add_po(tail);
  return canonical(std::move(g));
}

// A graph too wide for the traversal to stall.
Aig wide_graph() {
  Aig g = Aig::with_inputs(256);
  std::mt19937 random(11);
  std::vector<Lit> layer(1u << 15);
  for (auto& lit : layer) lit = g.add_and(g.pi_lit(random() % 256), g.pi_lit(random() % 256));
  for (unsigned depth = 0; depth < 12; ++depth) {
    for (auto& lit : layer)
      lit = g.add_and(lit, lit_not(layer[random() % layer.size()]));
  }
  for (std::size_t i = 0; i < layer.size(); i += 16) g.add_po(layer[i]);
  return canonical(std::move(g));
}

void check_analysis(const Aig& g, const char* name, std::optional<bool> expect_ranked) {
  Analysis expect;
  analyze(g, expect);
  gpu::DeviceAig device;
  if (!check_gpu(gpu::upload_resident(g, device), "upload")) return;
  for (const auto mode : {gpu::ResidentLevels::measured, gpu::ResidentLevels::ranked}) {
    gpu::DeviceAnalysis analysis;
    Analysis got;
    if (!check_gpu(gpu::analyze_resident(device, analysis, nullptr, mode), "analyze")) return;
    if (!check_gpu(gpu::download(analysis, got), "download analysis")) return;
    const bool equal = got.fanout == expect.fanout && got.level == expect.level &&
                       got.rev_level == expect.rev_level && got.depth == expect.depth;
    if (!equal) std::println(stderr, "{}: device analysis differs from the host", name);
    CHECK(equal);
    if (mode == gpu::ResidentLevels::measured) {
      std::println("{}: ands {}, depth {}, levels {}", name, g.num_ands(), expect.depth,
                   analysis.ranked() ? "ranked" : "walked");
      if (expect_ranked) CHECK(analysis.ranked() == *expect_ranked);
    } else {
      CHECK(analysis.ranked());
    }
  }
}

// Ranking must not depend on the IDs being topological, as after a commit.
void check_unordered(const Aig& g) {
  const auto levels = compute_levels(g);
  const NodeId n = g.num_nodes(), first = g.first_and();
  std::vector<NodeId> to(n);
  std::iota(to.begin(), to.end(), 0);
  std::shuffle(to.begin() + first, to.end(), std::mt19937(3));
  std::vector<Lit> fanin0(n), fanin1(n);
  std::vector<std::uint32_t> expect(n), got;
  const auto move = [&](Lit lit) { return make_lit(to[lit_id(lit)], lit_is_complement(lit)); };
  for (NodeId id = first; id < n; ++id) {
    fanin0[to[id]] = move(g.fanin0[id]);
    fanin1[to[id]] = move(g.fanin1[id]);
  }
  for (NodeId id = 0; id < n; ++id) expect[to[id]] = levels[id];
  bool acyclic = false;
  if (!check_gpu(gpu::detail::rank_unordered(fanin0, fanin1, first, got, acyclic), "rank")) return;
  CHECK(acyclic);
  CHECK(got == expect);
}

void check_cycles() {
  std::vector<std::uint32_t> level;
  bool acyclic = true;
  // Nodes 3 and 4 name each other.
  std::vector<Lit> fanin0{0, 0, 0, make_lit(4), make_lit(3), make_lit(1)};
  std::vector<Lit> fanin1{0, 0, 0, make_lit(1), make_lit(2), make_lit(2)};
  if (check_gpu(gpu::detail::rank_unordered(fanin0, fanin1, 3, level, acyclic), "rank cycle"))
    CHECK(!acyclic);
  // A ring through 100,000 nodes inside a longer chain. It must be reported
  // by the round that finds it, not after one round per node.
  const NodeId first = 2, n = first + 500000;
  fanin0.assign(n, 0);
  fanin1.assign(n, 0);
  for (NodeId id = first; id < n; ++id) {
    fanin0[id] = make_lit(id == first ? 1 : id - 1);
    fanin1[id] = make_lit(1);
  }
  fanin1[first + 200000] = make_lit(first + 299999);
  acyclic = true;
  if (check_gpu(gpu::detail::rank_unordered(fanin0, fanin1, first, level, acyclic), "rank ring"))
    CHECK(!acyclic);
  // A fanin outside the graph is reported the same way.
  fanin1[first + 200000] = make_lit(n + 7);
  acyclic = true;
  if (check_gpu(gpu::detail::rank_unordered(fanin0, fanin1, first, level, acyclic), "rank range"))
    CHECK(!acyclic);
  fanin0 = {0, 0};
  fanin1 = {0, 0};
  if (check_gpu(gpu::detail::rank_unordered(fanin0, fanin1, 2, level, acyclic), "rank empty")) {
    CHECK(acyclic);
    CHECK(level == std::vector<std::uint32_t>(2, 0));
  }
  fanin0 = {0, 0, 0, make_lit(1)};
  fanin1 = {0, 0, 0, make_lit(2)};
  if (check_gpu(gpu::detail::rank_unordered(fanin0, fanin1, 3, level, acyclic), "rank one AND")) {
    CHECK(acyclic);
    CHECK(level == std::vector<std::uint32_t>({0, 0, 0, 1}));
  }
}

ReplacementRecord winner(const CommitTrace& t, std::size_t index) {
  ReplacementRecord rep;
  std::memcpy(&rep, t.winners.data() + index * (sizeof(rep) / sizeof(Lit)), sizeof(rep));
  return rep;
}

// The sequential depth budget: roots in reverse ID order, each replacement
// kept only if it fits under the cap its users left for the root.
std::vector<std::uint32_t> host_budget(const CommitTrace& t) {
  const NodeId n = static_cast<NodeId>(t.fanin0.size());
  const NodeId capacity = 2 * n - t.first_and;
  const auto count = t.winners.size() / (sizeof(ReplacementRecord) / sizeof(Lit));
  std::vector<std::uint32_t> index(n, 0), required(n), rejected(n, 0);
  for (std::size_t i = 0; i < count; ++i) index[winner(t, i).match.root] = i + 1;
  for (NodeId id = 0; id < n; ++id) {
    const auto dist = t.rev_level[id] - 1;
    const auto cap = t.bound >= dist ? std::min(t.bound - dist, capacity) : 0;
    required[id] = std::max(t.level[id], cap);
  }
  for (NodeId root = n; root-- > t.first_and;) {
    const auto limit = required[root];
    const auto constrain = [&](NodeId id, std::uint32_t cap) {
      if (id >= t.first_and && id < root) required[id] = std::min(required[id], cap);
    };
    const auto fanin_limit = limit ? limit - 1 : 0;
    constrain(lit_id(t.fanin0[root]), fanin_limit);
    constrain(lit_id(t.fanin1[root]), fanin_limit);
    if (!index[root]) continue;
    const auto rep = winner(t, index[root] - 1);
    std::uint32_t local[rwr::kMaxSubgraphNodes]{};
    const auto level_of = [&](Lit lit) {
      const NodeId id = lit_id(lit);
      if (id >= n) return local[id - n];
      return id < root ? t.level[id] : required[id];
    };
    for (unsigned i = 0; i < rep.and_count; ++i)
      local[i] = 1 + std::max(level_of(rep.ands[2 * i]), level_of(rep.ands[2 * i + 1]));
    if (level_of(rep.output) > limit) {
      rejected[root] = kRejected;
      continue;
    }
    std::fill_n(local, rep.and_count, kWaiting);
    const auto require = [&](Lit lit, std::uint32_t cap) {
      const NodeId id = lit_id(lit);
      if (id < n) {
        constrain(id, cap);
      } else {
        local[id - n] = std::min(local[id - n], cap);
      }
    };
    require(rep.output, limit);
    for (unsigned i = rep.and_count; i-- > 0;) {
      if (local[i] == kWaiting) continue;
      const auto cap = local[i] ? local[i] - 1 : 0;
      require(rep.ands[2 * i], cap);
      require(rep.ands[2 * i + 1], cap);
    }
  }
  return rejected;
}

// Depth-first order of a graph with arbitrary IDs. With aliases, a replaced
// root has one edge and each cycle restores the fanins of one such root.
// Returns false for a cycle that cannot be broken.
bool host_order(std::vector<Lit> first, std::vector<Lit> second, NodeId first_and,
                const CommitTrace* aliases, std::vector<NodeId>& topological,
                std::vector<std::uint32_t>& level, std::vector<NodeId>& dropped) {
  const NodeId n = static_cast<NodeId>(first.size());
  std::vector<NodeId> order(n, kWaiting), stack;
  level.assign(n, 0);
  topological.clear();
  dropped.clear();
  for (NodeId i = 0; i < first_and; ++i) order[i] = i;
  NodeId next = first_and;
  const auto right = [&](NodeId node) {
    return aliases && second[node] == kWaiting ? 0 : lit_id(second[node]);
  };
  const auto finish = [&](NodeId node, NodeId a, NodeId c) {
    order[node] = next++;
    topological.push_back(node);
    level[node] = 1 + std::max(level[a], level[c]);
  };
  for (NodeId i = first_and; i < n; ++i) {
    if (order[i] != kWaiting) continue;
    stack.push_back(i);
    order[i] = kParked;
    while (!stack.empty()) {
      const auto node = stack.back();
      const auto a = lit_id(first[node]), c = right(node);
      if (a >= n || c >= n) return false;
      if (order[a] < kParked && order[c] < kParked) {
        finish(node, a, c);
        stack.pop_back();
        continue;
      }
      const auto child = order[a] >= kParked ? a : c;
      if (order[child] == kWaiting) {
        order[child] = kParked;
        stack.push_back(child);
        continue;
      }
      if (!aliases) return false;
      auto hit = stack.rbegin();
      for (;; ++hit) {
        if (*hit < aliases->fanin0.size() && second[*hit] == kWaiting) break;
        if (*hit == child) return false;
      }
      const auto root = *hit;
      dropped.push_back(root);
      first[root] = aliases->fanin0[root];
      second[root] = aliases->fanin1[root];
      while (stack.back() != root) {
        order[stack.back()] = kWaiting;
        stack.pop_back();
      }
    }
  }
  return true;
}

std::vector<std::uint32_t> host_prune(const CommitTrace& t, std::span<const NodeId> topological,
                                      std::span<const std::uint32_t> level,
                                      std::span<const NodeId> map) {
  const NodeId n = static_cast<NodeId>(t.fanin0.size());
  std::vector<std::uint32_t> reverse(t.trial0.size(), 0), pruned(n, 0);
  for (const auto lit : t.trial_pos) reverse[lit_id(lit)] = 1;
  for (auto it = topological.rbegin(); it != topological.rend(); ++it) {
    const auto next = reverse[*it] + 1;
    for (const auto lit : {t.trial0[*it], t.trial1[*it]})
      reverse[lit_id(lit)] = std::max(reverse[lit_id(lit)], next);
  }
  const auto level_of = [&](NodeId id) {
    if (id < t.first_and) return 0u;
    return map[id] == kWaiting ? t.level[id] : level[map[id]];
  };
  const auto max_path = std::uint64_t{t.bound} + 1;
  for (NodeId root = t.first_and; root < n; ++root) {
    const auto mapped = map[root];
    if (mapped == kWaiting) continue;
    const auto current = level[mapped];
    if (current + std::uint64_t{reverse[mapped]} <= max_path ||
        current + std::uint64_t{t.rev_level[root]} <= max_path) continue;
    const auto restored = 1 + std::max(level_of(lit_id(t.fanin0[root])),
                                       level_of(lit_id(t.fanin1[root])));
    if (current > restored) pruned[root] = kRejected;
  }
  return pruned;
}

struct TraceCounts {
  unsigned commits = 0, budgets = 0, prunes = 0, published = 0;
  unsigned uphill = 0;     // batches with a replacement naming a node at or above its root
  unsigned cycles = 0;     // batches where the host search found a cycle
  unsigned abandoned = 0;  // attempts the device gave up on
  unsigned kept = 0;       // cyclic for the host search, finished without a drop on the device
  unsigned followups = 0;  // follow-up rounds of plain passes that began with a ranked commit
};

void check_trace(const CommitTrace& t, const char* name, TraceCounts& counts) {
  ++counts.commits;
  const NodeId n = static_cast<NodeId>(t.fanin0.size());
  const auto fail = [&](const char* what) {
    std::println(stderr, "{}: retry {} bound {}: {}", name, t.retry, t.bound, what);
    ++test::g_failures;
  };
  // The analysis the batch was selected on, seeded by the previous commit.
  Aig before = Aig::with_inputs(t.first_and - 1);
  before.fanin0 = t.fanin0;
  before.fanin1 = t.fanin1;
  before.pos = t.pos;
  Analysis timing;
  analyze(before, timing);
  if (timing.level != t.level || timing.rev_level != t.rev_level)
    fail("device analysis differs from the host");
  if (t.retry == kRetryBudget) {
    ++counts.budgets;
    const auto expect = host_budget(t);
    std::size_t differ = 0;
    for (NodeId id = t.first_and; id < n; ++id)
      differ += (expect[id] == kRejected) != (t.rejected[id] == kRejected);
    if (differ) fail("device depth budget differs from the host walk");
  }
  std::vector<NodeId> topological, dropped;
  std::vector<std::uint32_t> level;
  counts.uphill += t.uphill != 0;
  if (!host_order(t.raw0, t.raw1, t.first_and, &t, topological, level, dropped))
    fail("host could not order the raw batch");
  counts.cycles += !dropped.empty();
  // Without an uphill replacement a batch cannot contain a cycle.
  if (!dropped.empty() && !t.uphill) fail("a cycle without an uphill replacement");
  if (!t.finished) {
    ++counts.abandoned;
    return;
  }
  const bool device_dropped = std::ranges::count(t.dropped, kWaiting) != 0;
  // Simplification may dissolve a cycle of the raw batch; the result is then
  // acyclic and keeps a root the host search would have restored.
  counts.kept += !dropped.empty() && !device_dropped;
  if (device_dropped && !t.uphill) fail("device dropped winners without an uphill replacement");

  if (!host_order(t.trial0, t.trial1, t.first_and, nullptr, topological, level, dropped)) {
    fail("compact graph has a cycle");
    return;
  }
  if (level != t.trial_level) fail("ranked levels of the compact graph differ from the host");
  std::uint32_t depth = 0;
  for (const auto lit : t.trial_pos) depth = std::max(depth, level[lit_id(lit)]);
  if (depth != t.depth) fail("PO depth differs from the host");

  if (!t.pruned.empty()) {
    ++counts.prunes;
    // The host rule runs on the device's old-to-compact mapping.
    if (t.map.size() != n) {
      fail("prune mapping is missing");
    } else if (host_prune(t, topological, level, t.map) != t.pruned) {
      fail("device prune mask differs from the host");
    }
  }
  if (t.final0.empty()) return;
  ++counts.published;
  // Published IDs are the compact IDs in a stable order by level.
  const NodeId m = static_cast<NodeId>(t.trial0.size());
  std::vector<NodeId> sorted(m - t.first_and), to(m);
  std::iota(sorted.begin(), sorted.end(), t.first_and);
  std::ranges::stable_sort(sorted, {}, [&](NodeId id) { return level[id]; });
  std::iota(to.begin(), to.begin() + t.first_and, 0);
  for (NodeId i = 0; i < sorted.size(); ++i) to[sorted[i]] = t.first_and + i;
  const auto move = [&](Lit lit) { return make_lit(to[lit_id(lit)], lit_is_complement(lit)); };
  std::vector<Lit> first(m, 0), second(m, 0), pos(t.trial_pos.size());
  for (NodeId id = t.first_and; id < m; ++id) {
    const auto a = move(t.trial0[id]), c = move(t.trial1[id]);
    first[to[id]] = std::min(a, c);
    second[to[id]] = std::max(a, c);
  }
  std::ranges::transform(t.trial_pos, pos.begin(), move);
  if (first != t.final0 || second != t.final1 || pos != t.final_pos)
    fail("published graph differs from the host numbering");
}

bool same_function(const Aig& a, const Aig& b) {
  if (a.num_pis != b.num_pis || a.num_pos() != b.num_pos()) return false;
  std::mt19937_64 random(5);
  std::vector<std::uint64_t> pis(a.num_pis);
  for (unsigned round = 0; round < 8; ++round) {
    for (auto& word : pis) word = random();
    if (test::simulate(a, pis) != test::simulate(b, pis)) return false;
  }
  return true;
}

// resyn2 with every ranked commit traced and replayed on the host.
TraceCounts check_chain(const Aig& input, std::uint32_t bound, const char* name) {
  TraceCounts counts;
  gpu::RewriteEngine engine;
  std::vector<CommitTrace> traces;
  engine.trace_ranked_commits(&traces);
  const Aig* next = &input;
  const auto step = [&](auto result, const char* pass) {
    if (!result) {
      std::println(stderr, "{}: {}: {}", name, pass, result.error().message);
      ++test::g_failures;
      return;
    }
    CHECK(result->depth <= bound);
    const std::vector<std::uint32_t>* mask = nullptr;
    for (const auto& trace : traces) {
      check_trace(trace, name, counts);
      // A prune retry must start from the mask the first attempt produced.
      if (!trace.pruned.empty()) mask = &trace.pruned;
      if (trace.retry == kRetryPrune) CHECK(mask && trace.rejected == *mask);
    }
    traces.clear();
    next = nullptr;
  };
  // The follow-up rounds of a pass work on the graph its ranked commit numbered.
  const auto plain = [&](const char* pass) {
    std::vector<gpu::RoundStats> profile;
    auto result = engine.rewrite(next, bound, 1, false, &profile);
    if (!traces.empty() && !traces.back().final0.empty()) {
      for (const auto& round : profile) counts.followups += round.followup_rounds;
    }
    step(std::move(result), pass);
  };
  step(engine.balance(next, bound, false), "balance");
  plain("rewrite");
  step(engine.refactor(next, bound, 10, false), "refactor");
  step(engine.balance(next, bound, false), "balance");
  plain("rewrite");
  step(engine.rewrite(next, bound, 1, true), "rewrite -z");
  step(engine.balance(next, bound, false), "balance");
  step(engine.refactor(next, bound, 10, true), "refactor -z");
  step(engine.rewrite(next, bound, 1, true), "rewrite -z");
  step(engine.balance(next, bound, false), "balance");
  const auto output = engine.download();
  CHECK_OK(output);
  if (output) {
    CHECK_OK(check_canonical(*output));
    CHECK(depth(*output) <= bound);
    CHECK(same_function(input, *output));
    std::println("{}: ands {} -> {}, depth {} -> {}, ranked commits {} (published {}), "
                 "budgets {}, prunes {}, uphill batches {}, host cycles {}, abandoned {}, "
                 "cycles dissolved {}, follow-up rounds after a ranked commit {}",
                 name, input.num_ands(), output->num_ands(), depth(input), depth(*output),
                 counts.commits, counts.published, counts.budgets, counts.prunes, counts.uphill,
                 counts.cycles, counts.abandoned, counts.kept, counts.followups);
  }
  return counts;
}

}  // namespace

// `balance; rewrite` on a benchmark file must reach an AND count that one batch per pass
// does not: test_gpu_deep --balance-rewrite FILE MAX_DEPTH MAX_ANDS
int check_balance_rewrite(const char* path, std::uint32_t bound, std::uint32_t max_ands) {
  const auto graph = read_aiger_file(path);
  CHECK_OK(graph);
  if (!graph) return test::finish("test_gpu_deep");
  gpu::RewriteEngine engine;
  const auto balanced = engine.balance(&*graph, bound, false);
  CHECK_OK(balanced);
  std::vector<gpu::RoundStats> profile;
  const auto rewritten = engine.rewrite(nullptr, bound, 1, false, &profile);
  CHECK_OK(rewritten);
  const auto output = engine.download();
  CHECK_OK(output);
  if (balanced && rewritten && output) {
    std::uint32_t rounds = 0;
    for (const auto& round : profile) rounds += round.followup_rounds;
    std::println("{}: ands {} -> {} -> {}, depth {} -> {}, follow-up rounds {}", path,
                 graph->num_ands(), balanced->ands, rewritten->ands, balanced->depth,
                 rewritten->depth, rounds);
    CHECK(rewritten->ands <= max_ands && rewritten->depth <= balanced->depth);
    CHECK(output->num_ands() == rewritten->ands && depth(*output) == rewritten->depth);
    CHECK_OK(check_canonical(*output));
    CHECK(same_function(*graph, *output));
    // A zero-gain batch frees few node slots. The spare ones must hold what the rounds
    // add, or the pass evaluates every listed root again on a renumbered graph.
    profile.clear();
    const auto zero = engine.rewrite(nullptr, bound, 1, true, &profile);
    CHECK_OK(zero);
    CHECK(profile.size() == 1 && profile[0].followup_committed > 0 &&
          profile[0].followup_restarts == 0);
  }
  return test::finish("test_gpu_deep");
}

int main(int argc, char** argv) {
  if (argc == 5 && std::string_view{argv[1]} == "--balance-rewrite") {
    return check_balance_rewrite(argv[2], static_cast<std::uint32_t>(std::stoul(argv[3])),
                                 static_cast<std::uint32_t>(std::stoul(argv[4])));
  }
  check_cycles();
  const auto chain = single_chain(100000);
  check_analysis(chain, "chain", true);
  check_unordered(chain);
  const auto ladder = ripple_ladder(6000);
  check_analysis(ladder, "ladder", true);
  check_unordered(ladder);
  const auto runs = narrow_runs(3, 8192, 5000);
  check_analysis(runs, "narrow runs", true);
  check_unordered(runs);
  const auto wide = wide_graph();
  check_analysis(wide, "wide", false);
  check_unordered(wide);
  check_analysis(single_chain(1), "one AND", false);

  const auto ladder_counts = check_chain(ladder, depth(ladder), "ladder");
  CHECK(ladder_counts.published > 0);
  const auto runs_counts = check_chain(runs, depth(runs), "narrow runs");
  CHECK(runs_counts.published > 0 && ladder_counts.followups + runs_counts.followups > 0);
  // A wide graph never takes the ranked commit.
  CHECK(check_chain(wide, depth(wide), "wide").commits == 0);

  for (int i = 1; i + 1 < argc; i += 2) {
    const auto graph = read_aiger_file(argv[i]);
    CHECK_OK(graph);
    if (!graph) continue;
    check_analysis(*graph, argv[i], std::nullopt);
    check_unordered(*graph);
    check_chain(*graph, static_cast<std::uint32_t>(std::stoul(argv[i + 1])), argv[i]);
  }
  return test::finish("test_gpu_deep");
}
