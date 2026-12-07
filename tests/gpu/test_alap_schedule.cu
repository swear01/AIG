#include <cstdio>

#include "aig/aig.hpp"
#include "alap.cuh"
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
  dangling_and_is_rejected();
  return test::finish("test_alap_schedule");
}
