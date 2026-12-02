// Exercise candidate evaluation through the same round used by the CLI.
#include <cstdint>
#include <optional>
#include <random>
#include <cuda_runtime_api.h>

#include "aig/canon.hpp"
#include "gpu/rewrite.hpp"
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
