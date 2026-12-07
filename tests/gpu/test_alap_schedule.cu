#include <cstdint>
#include <string>
#include <cstdio>
#include <random>
#include <vector>

#include "aig/aig.hpp"
#include "aig/canon.hpp"
#include "alap.cuh"
#include "gpu/rewrite.hpp"
#include "test_util.hpp"

namespace {

using namespace aig;

gpu::Status schedule(const Aig& graph) {
  gpu::DeviceAig resident;
  gpu::DeviceAnalysis analysis;
  if (auto status = gpu::upload_resident(graph, resident); !status) return status;
  if (auto status = gpu::analyze_resident(resident, analysis); !status) return status;
  gpu::detail::AlapCuts plan;
  return plan.prepare(resident.view(), analysis.view(), resident.depth(), true, nullptr);
}

void cone_prepares() {
  Aig graph = Aig::with_inputs(2);
  const auto a = graph.pi_lit(0), b = graph.pi_lit(1);
  graph.add_po(graph.add_and(a, b));
  const auto status = schedule(graph);
  CHECK(status);
  if (!status) std::fprintf(stderr, "%s\n", status.error().c_str());
}

Aig shallow_wide() {
  constexpr int kWidth = 64;
  Aig graph = Aig::with_inputs(kWidth);
  std::vector<Lit> cur;
  cur.reserve(kWidth);
  for (int i = 0; i < kWidth; ++i) cur.push_back(graph.pi_lit(i));
  for (int level = 0; level < 32; ++level) {
    std::vector<Lit> next;
    next.reserve(kWidth);
    for (int i = 0; i < kWidth; ++i) {
      Lit left = cur[i];
      Lit right = cur[(i + 1) % kWidth];
      if ((i + level) & 1) right = lit_not(right);
      next.push_back(graph.add_and(left, right));
    }
    cur = std::move(next);
  }
  for (Lit lit : cur) graph.add_po(lit);
  return graph;
}

bool same_patterns(const Aig& left, const Aig& right) {
  CHECK(left.num_pis == right.num_pis && left.pos.size() == right.pos.size());
  if (left.num_pis != right.num_pis || left.pos.size() != right.pos.size()) return false;
  std::mt19937_64 rng(2026);
  std::vector<std::uint64_t> patterns(left.num_pis);
  for (int sample = 0; sample < 8; ++sample) {
    for (auto& word : patterns) word = rng();
    if (test::simulate(left, patterns) != test::simulate(right, patterns)) return false;
  }
  return true;
}

void alap_rewrite_matches_asap() {
  auto graph = canonicalize(shallow_wide());
  CHECK(graph && graph->num_ands() >= 1024 && depth(*graph) <= 32 && graph->num_pis <= 64);
  if (!graph) return;
  gpu::RewriteEngine alap_engine(1, 0);
  gpu::RewriteEngine asap_engine(1, 0);
  alap_engine.set_cut_controls({.force_alap = true});
  gpu::RoundStats alap_stats;
  gpu::RoundStats asap_stats;
  auto alap = alap_engine.round(*graph, depth(*graph), &alap_stats);
  auto asap = asap_engine.round(*graph, depth(*graph), &asap_stats);
  CHECK(alap && asap);
  if (!alap || !asap) {
    if (!alap) std::fprintf(stderr, "alap: %s\n", alap.error().message.c_str());
    if (!asap) std::fprintf(stderr, "asap: %s\n", asap.error().message.c_str());
    return;
  }
  CHECK(alap_stats.cuts_ns == 0 && alap_stats.eval_ns > 0);
  CHECK(asap_stats.cuts_ns > 0);
  CHECK(alap->num_ands() == asap->num_ands());
  CHECK(same_patterns(*alap, *asap));
}

Aig dead_cone() {
  Aig graph = Aig::with_inputs(4);
  graph.add_po(graph.add_and(graph.pi_lit(0), graph.pi_lit(1)));
  std::vector<Lit> cur;
  for (int i = 0; i < 4; ++i) cur.push_back(graph.pi_lit(i));
  for (int level = 0; level < 32; ++level) {
    std::vector<Lit> next;
    next.reserve(40);
    for (int i = 0; i < 40; ++i) {
      Lit right = cur[(i + 1) % cur.size()];
      if (i & 1) right = lit_not(right);
      next.push_back(graph.add_and(cur[i % cur.size()], right));
    }
    cur = std::move(next);
  }
  return graph;
}

void dead_cone_falls_back() {
  Aig graph = dead_cone();
  CHECK(graph.num_ands() >= 1024);
  gpu::RewriteEngine engine(1, 0);
  engine.set_cut_controls({.force_alap = true});
  auto rewritten = engine.rewrite(&graph, depth(graph), 1, false, nullptr);
  CHECK(!rewritten);
  if (!rewritten) {
    const auto& message = rewritten.error().message;
    CHECK(message.find("does not cover every AND") == std::string::npos);
    CHECK(message.find("beyond the graph depth") != std::string::npos);
  }
}

void dangling_and_is_rejected() {
  Aig graph = Aig::with_inputs(3);
  const auto a = graph.pi_lit(0), b = graph.pi_lit(1), c = graph.pi_lit(2);
  graph.add_po(graph.add_and(a, b));
  graph.add_and(graph.add_and(a, c), b);
  const auto status = schedule(graph);
  CHECK(!status && status.error() == "GPU ALAP schedule does not cover every AND");
}

}  // namespace

int main() {
  cone_prepares();
  alap_rewrite_matches_asap();
  dead_cone_falls_back();
  dangling_and_is_rejected();
  return test::finish("test_alap_schedule");
}
