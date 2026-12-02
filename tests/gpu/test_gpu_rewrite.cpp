// Exercise candidate evaluation through the same round used by the CLI.
#include <array>
#include <cstdint>
#include <optional>
#include <random>
#include <string_view>
#include <cuda_runtime_api.h>

#include "aig/canon.hpp"
#include "gpu/rewrite.hpp"
#include "commit.cuh"
#include "test_util.hpp"

namespace {

using namespace aig;

Result<Aig> check_round(gpu::RewriteEngine& engine, const Aig& graph,
                        std::uint32_t max_depth, gpu::RoundStats* stats = nullptr) {
  auto rewritten = engine.round(graph, max_depth, stats);
  CHECK_OK(rewritten);
  if (!rewritten) return rewritten;

  auto canonical = check_canonical(*rewritten);
  CHECK_OK(canonical);
  if (!canonical) return std::unexpected(canonical.error());
  CHECK(depth(*rewritten) <= max_depth);
  CHECK(rewritten->num_ands() <= graph.num_ands());
  CHECK(rewritten->num_pis == graph.num_pis);
  CHECK(test::truth_tables(*rewritten) == test::truth_tables(graph));
  auto again = canonicalize(*rewritten);
  CHECK(again && *again == *rewritten);
  return rewritten;
}

void noncanonical_input(gpu::RewriteEngine& engine) {
  Aig graph = Aig::with_inputs(2);
  const auto a = graph.pi_lit(0), b = graph.pi_lit(1);
  graph.add_po(graph.add_and(a, b));
  graph.add_po(graph.add_and(a, b));
  graph.add_and(graph.pos[0], b);
  auto result = check_round(engine, graph, depth(graph));
  CHECK(result && result->num_ands() == 1);
}

void small_cuts(gpu::RewriteEngine& engine) {
  Aig graph = Aig::with_inputs(2);
  const Lit a = graph.pi_lit(0), b = graph.pi_lit(1);
  const Lit p = graph.add_and(a, b), q = graph.add_and(a, lit_not(b));
  const Lit not_a = graph.add_and(lit_not(p), lit_not(q));
  graph.add_po(not_a);
  graph.add_po(graph.add_and(p, q));
  graph.add_po(lit_not(not_a));
  graph.add_po(not_a);
  graph.add_po(kLitTrue);
  auto canonical = canonicalize(graph);
  CHECK_OK(canonical);
  if (!canonical) return;

  auto rewritten = check_round(engine, *canonical, depth(*canonical));
  CHECK(rewritten && rewritten->num_ands() == 0);
}

void reuse_later_node(gpu::RewriteEngine& engine) {
  Aig graph = Aig::with_inputs(3);
  const Lit a = graph.pi_lit(0), b = graph.pi_lit(1), c = graph.pi_lit(2);
  const Lit ab = graph.add_and(a, b), ac = graph.add_and(a, c);
  const Lit root = graph.add_and(ab, ac);
  // The later b&c node is outside the MFFC and supplies a free intermediate.
  const Lit bc = graph.add_and(b, c);
  graph.add_po(root);
  graph.add_po(bc);
  auto canonical = canonicalize(graph);
  CHECK_OK(canonical);
  if (!canonical) return;

  gpu::RoundStats stats;
  auto rewritten = check_round(engine, *canonical, depth(*canonical), &stats);
  CHECK(rewritten && rewritten->num_ands() == 2);
  CHECK(stats.commit.gain_sum == 2);
}

void depth_limit(gpu::RewriteEngine& engine) {
  Aig graph = Aig::with_inputs(4);
  const Lit a = graph.pi_lit(0), b = graph.pi_lit(1);
  const Lit c = graph.add_and(graph.pi_lit(2), graph.pi_lit(3));
  const Lit ab = graph.add_and(a, b);
  const Lit root = graph.add_and(ab, c);
  const Lit bc = graph.add_and(b, c);
  graph.add_po(root);
  graph.add_po(bc);
  auto canonical = canonicalize(graph);
  CHECK_OK(canonical);
  if (!canonical) return;
  const auto original_depth = depth(*canonical);
  CHECK(original_depth == 2);
  CHECK_ERR(engine.round(*canonical, original_depth - 1), ErrorCode::kInvalidGraph);

  auto tight = check_round(engine, *canonical, original_depth);
  CHECK(tight && tight->num_ands() == 4);
  auto slack = check_round(engine, *canonical, original_depth + 1);
  CHECK(slack && slack->num_ands() == 3);
}

// Inject winners whose joint depth or dependencies cannot be obtained by
// rewriting one root at a time. These tests exercise the commit policy itself.
void device_commit_policy() {
  const auto run = [](const Aig& graph, const std::array<gpu::ReplacementRecord, 2>& records,
                      unsigned bound, gpu::detail::DepthRetry mode,
                      std::string_view expected_error = {}) {
    gpu::DeviceAig source;
    gpu::DeviceAnalysis analysis;
    gpu::detail::WordBuffer selected, scratch, scan, output;
    gpu::detail::CommitResult result;
    if (!gpu::upload_resident(graph, source) || !gpu::analyze_resident(source, analysis)) {
      CHECK(false);
      return std::pair{result, Aig{}};
    }
    std::vector<std::uint32_t> index(graph.num_nodes());
    for (unsigned i = 0; i < records.size(); ++i) index[records[i].match.root] = i + 1;
    const auto words = sizeof(records) / sizeof(std::uint32_t);
    if (!selected.reserve(2 + index.size() + words)) {
      CHECK(false);
      return std::pair{result, Aig{}};
    }
    const std::uint32_t counts[] = {2, 2};
    auto* data = selected.data();
    auto* replacements = reinterpret_cast<gpu::ReplacementRecord*>(data + 2 + index.size());
    CHECK(cudaMemcpy(data, counts, sizeof(counts), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(data + 2, index.data(), index.size() * sizeof(index[0]),
                     cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(replacements, records.data(), sizeof(records),
                     cudaMemcpyHostToDevice) == cudaSuccess);
    gpu::AigView view;
    auto status = gpu::detail::commit_device(source.view(), analysis.view(),
        {data, data + 1, replacements, data + 2}, bound, mode, scratch, scan, output, view, result);
    if (!expected_error.empty()) {
      CHECK(!status && status.error() == expected_error);
      return std::pair{result, Aig{}};
    }
    CHECK(status);
    if (!view.node_count || result.unresolved || result.depth > bound) return std::pair{result, Aig{}};
    Aig next;
    next.num_pis = graph.num_pis;
    next.fanin0.resize(view.node_count);
    next.fanin1.resize(view.node_count);
    next.pos.resize(view.po_count);
    auto copy = [](std::vector<Lit>& dst, const Lit* src) {
      return cudaMemcpy(dst.data(), src, dst.size() * sizeof(Lit), cudaMemcpyDeviceToHost);
    };
    CHECK(copy(next.fanin0, view.fanin0) == cudaSuccess);
    CHECK(copy(next.fanin1, view.fanin1) == cudaSuccess);
    CHECK(copy(next.pos, view.pos) == cudaSuccess);
    CHECK_OK(check_canonical(next));
    CHECK(test::truth_tables(next) == test::truth_tables(graph));
    CHECK(depth(next) == result.depth);
    return std::pair{result, next};
  };

  using gpu::detail::DepthRetry;
  auto graph = Aig::with_inputs(3);
  const auto a = graph.pi_lit(0), b = graph.pi_lit(1), c = graph.pi_lit(2);
  const auto p = graph.add_and(a, b), q = graph.add_and(p, c);
  graph.add_po(q);
  const auto local0 = make_lit(graph.num_nodes()), local1 = local0 + 2;
  const std::array<gpu::ReplacementRecord, 2> deeper{{
      {{lit_id(p), -1, 2, 0, 0}, local1, 2, {a, b, a, local0}},
      {{lit_id(q), 0, 2, 0, 0}, local0, 1, {p, c}},
  }};
  const auto [initial, unused] = run(graph, deeper, 2, DepthRetry::none);
  CHECK(initial.depth == 3);
  const auto [filtered, shallow] = run(graph, deeper, 2, DepthRetry::selective);
  CHECK(filtered.depth == 2 && filtered.committed == 1 && shallow.num_ands() == 2);

  {
    gpu::detail::WordBuffer scratch, scan, output;
    gpu::AigView view;
    gpu::detail::CommitResult result;
    const auto empty = gpu::detail::commit_device({}, {}, {}, 0, DepthRetry::none,
                                                   scratch, scan, output, view, result);
    CHECK(!empty && empty.error() == "GPU commit requires a device selection");
  }
  const std::array<gpu::ReplacementRecord, 2> oversized{{
      {{lit_id(p), 0, 5, 0, 0}, local0 + 8, 5,
       {a, b, lit_not(local0), c, lit_not(local0 + 2), b,
        lit_not(local0 + 4), c, lit_not(local0 + 6), b}},
      deeper[1],
  }};
  (void)run(graph, oversized, 10, DepthRetry::none, "GPU commit exceeded rebuild capacity");


  graph = Aig::with_inputs(3);
  const auto ab = graph.add_and(a, b), first = graph.add_and(ab, c);
  const auto bc = graph.add_and(b, c), second = graph.add_and(a, bc);
  const auto x = graph.add_and(a, second), y = graph.add_and(b, first);
  graph.add_po(x);
  graph.add_po(y);
  const std::array<gpu::ReplacementRecord, 2> cycle{{
      {{lit_id(first), 1, 3, 0, 0}, x, 0, {}},
      {{lit_id(second), 1, 3, 0, 0}, y, 0, {}},
  }};
  const auto [broken, acyclic] = run(graph, cycle, 4, DepthRetry::none);
  CHECK(broken.unresolved == 0 && broken.dropped == 1 && broken.committed == 1);
  CHECK(acyclic.num_ands() > 0);
}

void resident_snapshot() {
  gpu::RewriteEngine engine(1, 0);
  Aig original = Aig::with_inputs(3);
  const Lit a = original.pi_lit(0), b = original.pi_lit(1), c = original.pi_lit(2);
  const auto p = original.add_and(a, b), q = original.add_and(a, lit_not(b));
  original.add_po(original.add_and(lit_not(p), lit_not(q)));
  original.add_po(original.add_and(p, c));
  auto graph = canonicalize(original);
  CHECK_OK(graph);
  if (!graph) return;

  std::vector<gpu::RoundStats> rounds;
  const auto bound = depth(*graph);
  auto first = engine.rewrite(&*graph, bound, 0, false, &rounds);
  CHECK(first && first->ands < graph->num_ands());
  CHECK(rounds.size() >= 2 && rounds.front().upload_ns > 0);
  for (std::size_t i = 1; i < rounds.size(); ++i) CHECK(rounds[i].upload_ns == 0);
  auto snapshot = engine.download();
  CHECK(snapshot && check_canonical(*snapshot));
  CHECK(snapshot && test::truth_tables(*snapshot) == test::truth_tables(*graph));
  CHECK(snapshot && first && depth(*snapshot) == first->depth && first->depth <= bound);
  if (!snapshot || !first) return;

  Aig invalid = *graph;
  invalid.pos[0] = make_lit(invalid.num_nodes());
  CHECK_ERR(engine.rewrite(&invalid, bound, 1, false), ErrorCode::kInvalidGraph);
  auto after_failure = engine.download();
  CHECK(after_failure && *after_failure == *snapshot);
  auto later = engine.rewrite(nullptr, bound, 1, true, &rounds);
  CHECK_OK(later);
  CHECK(rounds.size() == 1 && rounds.front().upload_ns == 0);

  engine.reset();
  CHECK_ERR(engine.download(), ErrorCode::kInvalidGraph);
  CHECK_ERR(engine.rewrite(nullptr, bound, 1, false), ErrorCode::kInvalidGraph);
  auto empty = Aig::with_inputs(2);
  empty.add_po(empty.pi_lit(1));
  CHECK_OK(engine.rewrite(&empty, 0, 0, true));
  auto result = engine.download();
  CHECK(result && *result == empty);
}

void stale_snapshot() {
  Aig original = Aig::with_inputs(2);
  original.add_po(original.add_and(original.pi_lit(0), original.pi_lit(1)));
  std::optional<gpu::DeviceAig> graph(std::in_place);
  gpu::DeviceAnalysis analysis;
  gpu::DeviceCutSet cuts;
  CHECK(gpu::upload(original, *graph));
  CHECK(gpu::analyze(*graph, analysis));
  CHECK(gpu::enumerate_cuts(*graph, analysis, cuts));

  CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
  graph.emplace();
  CHECK(gpu::upload(original, *graph));
  CHECK(!gpu::enumerate_cuts(*graph, analysis, cuts));
  CHECK(gpu::analyze(*graph, analysis));
  gpu::CandidateEvaluator eval;
  std::vector<Candidate> candidates;
  CHECK(!eval.run(*graph, analysis, cuts, 1, candidates));
  CHECK(gpu::enumerate_cuts(*graph, analysis, cuts));
  CHECK(eval.run(*graph, analysis, cuts, 1, candidates));
  gpu::SelectionStats selection;
  CHECK(eval.run_selected(*graph, analysis, cuts, 1, candidates, selection));
  CHECK(candidates.empty() && selection.candidates == 0);
}

void small_graph_fallback() {
  gpu::RewriteEngine engine;
  Aig graph = Aig::with_inputs(2);
  graph.add_po(graph.add_and(graph.pi_lit(0), graph.pi_lit(1)));
  gpu::RoundStats stats;
  CHECK_OK(check_round(engine, graph, 1, &stats));
  CHECK(stats.device_bytes == 0 && stats.upload_ns == 0);
}

void short_snapshot_levels() {
  Aig graph = Aig::with_inputs(2);
  const Lit a = graph.pi_lit(0), b = graph.pi_lit(1);
  const Lit root = graph.add_and(a, b);
  graph.add_po(root);
  Candidate candidate;
  candidate.root = lit_id(root);
  candidate.rep.roots = {candidate.root};
  candidate.rep.ands = {{{RepRef::old_lit(a), RepRef::old_lit(b)}}};
  candidate.rep.outputs = {RepRef::local(0)};
  const std::vector<std::uint32_t> reverse(graph.num_nodes(), 1);
  const std::uint32_t winner = 0;
  Canonicalizer canon;
  CommitStats stats;
  auto result = commit(canon, graph, std::span{&candidate, 1}, std::span{&winner, 1},
                       {}, 0, &stats, {}, [&] { return SnapshotLevels{{}, reverse}; });
  CHECK_ERR(result, ErrorCode::kInvalidGraph);
  CHECK(!result && result.error().message == "snapshot levels are shorter than the graph");
  CHECK(stats.total_ns > 0);
}

void overlapping_owners(gpu::RewriteEngine& engine) {
  Aig graph = Aig::with_inputs(2);
  const Lit a = graph.pi_lit(0), b = graph.pi_lit(1);
  const Lit p = graph.add_and(a, b), q = graph.add_and(a, lit_not(b));
  const Lit not_a = graph.add_and(lit_not(p), lit_not(q));
  graph.add_po(graph.add_and(a, not_a));
  auto canonical = canonicalize(graph);
  CHECK_OK(canonical);
  if (!canonical) return;

  gpu::RoundStats stats;
  auto result = check_round(engine, *canonical, depth(*canonical), &stats);
  CHECK(result && result->num_ands() == 0);
  CHECK(stats.candidates >= 2 && stats.select.selected == 1);
}

void deep_narrow(gpu::RewriteEngine& engine) {
  Aig graph = Aig::with_inputs(3);
  Lit tail = graph.pi_lit(0);
  for (std::uint32_t i = 0; i < 1030; ++i) {
    tail = lit_not(graph.add_and(tail, graph.pi_lit(1 + i % 2)));
  }
  graph.add_po(tail);
  auto canonical = canonicalize(graph);
  CHECK_OK(canonical);
  if (canonical) (void)check_round(engine, *canonical, 1030);
}

void zero_gain(gpu::RewriteEngine& engine) {
  Aig graph = Aig::with_inputs(3);
  const Lit ab = graph.add_and(graph.pi_lit(0), graph.pi_lit(1));
  graph.add_po(graph.add_and(ab, graph.pi_lit(2)));
  graph.add_po(graph.pi_lit(0));  // Keep the three-leaf cut past the fanout-one filter.
  auto original = canonicalize(graph);
  CHECK_OK(original);
  if (!original) return;
  gpu::RoundStats positive, zero;
  CHECK_OK(engine.round(*original, 2, &positive));
  auto result = engine.round(*original, 2, &zero, true);
  CHECK(result && result->num_ands() == 2 && depth(*result) <= 2);
  CHECK(result && test::truth_tables(*result) == test::truth_tables(*original));
  CHECK(positive.commit.committed == 0);
  CHECK(zero.commit.committed == 1 && zero.commit.gain_sum == 0);
}

}  // namespace

int main() {
  gpu::RewriteEngine engine(1, 0);
  small_graph_fallback();
  short_snapshot_levels();
  resident_snapshot();
  device_commit_policy();
  noncanonical_input(engine);
  small_cuts(engine);
  overlapping_owners(engine);
  reuse_later_node(engine);
  depth_limit(engine);
  zero_gain(engine);
  deep_narrow(engine);
  stale_snapshot();

  std::mt19937_64 rng(2026);
  for (unsigned trial = 0; trial < 24; ++trial) {
    const std::uint32_t pis = 4 + trial % 5;
    auto graph = canonicalize(test::random_aig(rng, pis, 20 + 4 * trial, 1 + trial % 5));
    CHECK_OK(graph);
    if (graph) (void)check_round(engine, *graph, depth(*graph));
  }
  (void)check_round(engine, Aig::with_inputs(0), 0);  // reuse workspace on a smaller graph
  return test::finish("test_gpu_rewrite");
}
