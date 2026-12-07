#include <cstdio>
#include <cstdlib>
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

void alap_rewrite_matches_asap() {
  auto graph = canonicalize(shallow_wide());
  CHECK(graph && graph->num_ands() >= 1024 && depth(*graph) <= 32);
  if (!graph) return;
  gpu::RewriteEngine alap_engine(1, 0);
  gpu::RewriteEngine asap_engine(1, 0);
  setenv("AIG_CUT_ALAP_FORCE", "1", 1);
  auto alap = alap_engine.round(*graph, depth(*graph));
  unsetenv("AIG_CUT_ALAP_FORCE");
  auto asap = asap_engine.round(*graph, depth(*graph));
  CHECK(alap && asap);
  if (!alap || !asap) {
    if (!alap) std::fprintf(stderr, "alap: %s\n", alap.error().message.c_str());
    if (!asap) std::fprintf(stderr, "asap: %s\n", asap.error().message.c_str());
    return;
  }
  CHECK(alap->num_ands() == asap->num_ands());
  CHECK(test::truth_tables(*alap) == test::truth_tables(*asap));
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
  dangling_and_is_rejected();
  return test::finish("test_alap_schedule");
}
