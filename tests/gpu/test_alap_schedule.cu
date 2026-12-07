#include <random>
#include <vector>

#include "aig/canon.hpp"
#include "alap.cuh"
#include "gpu/rewrite.hpp"
#include "test_util.hpp"

namespace {

using namespace aig;

Aig ladder(unsigned width, unsigned layers) {
  Aig graph = Aig::with_inputs(2 * width);
  std::vector<Lit> values(width);
  for (unsigned i = 0; i < width; ++i) values[i] = graph.pi_lit(i);
  for (unsigned layer = 0; layer < layers; ++layer) {
    for (unsigned i = 0; i < width; ++i) {
      const auto input = graph.pi_lit(width + (i + layer) % width) ^ (layer & 1u);
      values[i] = graph.add_and(values[i], input);
    }
  }
  // An early cut remains live until a consumer several batches later.
  graph.add_po(graph.add_and(values[0], make_lit(graph.first_and())));
  for (unsigned i = 1; i < width; ++i) graph.add_po(values[i]);
  return graph;
}

void same_cut_order_after_reuse(unsigned width, unsigned layers) {
  const auto graph = ladder(width, layers);
  gpu::DeviceAig device;
  gpu::DeviceAnalysis analysis;
  gpu::DeviceCutSet full;
  CutSet reference;
  CHECK(gpu::upload_resident(graph, device));
  CHECK(gpu::analyze_resident(device, analysis));
  CHECK(gpu::prepare_schedule(device, analysis, nullptr, false));
  CHECK(gpu::prepare_schedule(device, analysis));
  CHECK(gpu::enumerate_cuts(device, analysis, full));
  const auto status = gpu::download(full, reference);
  CHECK(status);
  if (!status) return;

  gpu::detail::AlapCuts plan;
  const auto prepared = plan.prepare(device.view(), analysis.view(), device.depth(), nullptr);
  CHECK(prepared && *prepared);
  if (!prepared || !*prepared) return;
  CHECK(plan.capacity < graph.num_ands() && plan.batches.size() > 2);
  std::vector<NodeId> order(graph.num_ands());
  std::vector<NodeId> locations(graph.num_nodes());
  std::vector<unsigned> counts(plan.capacity + 1);
  std::vector<gpu::detail::PackedCut> cuts(counts.size() * (kMaxCutsPerNode - 1));
  const auto copy = [](auto& dst, const auto* src) {
    return cudaMemcpy(dst.data(), src, dst.size() * sizeof(dst[0]), cudaMemcpyDeviceToHost) ==
           cudaSuccess;
  };
  CHECK(copy(order, plan.order));
  for (std::size_t batch = 1; batch < plan.batches.size(); ++batch) {
    const auto first = plan.batches[batch - 1], next = plan.batches[batch];
    CHECK(plan.enumerate(device.view(), analysis.view(), first, next, nullptr));
    CHECK(copy(locations, plan.place));
    CHECK(copy(counts, plan.cuts.count));
    CHECK(copy(cuts, reinterpret_cast<const gpu::detail::PackedCut*>(plan.cuts.leaves)));
    for (auto i = plan.begin[first]; i < plan.begin[next]; ++i) {
      const auto root = order[i], physical = locations[root];
      CHECK(physical && physical <= plan.capacity);
      if (!physical || physical > plan.capacity) continue;
      const auto expected = reference.of(root);
      CHECK(counts[physical] == expected.size());
      for (std::size_t slot = 1; slot < expected.size(); ++slot) {
        const auto& cut = cuts[std::size_t{physical} * (kMaxCutsPerNode - 1) + slot - 1];
        CHECK(((cut.meta >> 26) & 7u) == expected[slot].size);
        CHECK((cut.meta & 0xffffu) == expected[slot].truth);
        for (unsigned l = 0; l < kMaxCutLeaves; ++l)
          CHECK(cut.leaves[l] == expected[slot].leaves[l]);
      }
    }
    CHECK(plan.release_slots(first, next, nullptr));
  }
}

void uncovered_schedule_is_rejected() {
  Aig graph = Aig::with_inputs(3);
  const auto a = graph.pi_lit(0), b = graph.pi_lit(1), c = graph.pi_lit(2);
  graph.add_po(graph.add_and(a, b));
  graph.add_and(graph.add_and(a, c), b);
  gpu::DeviceAig device;
  gpu::DeviceAnalysis analysis;
  CHECK(gpu::upload_resident(graph, device));
  CHECK(gpu::analyze_resident(device, analysis));
  gpu::detail::AlapCuts plan;
  const auto prepared = plan.prepare(device.view(), analysis.view(), device.depth(), nullptr);
  CHECK(prepared && !*prepared);
}

// Each block is a & c written with redundant terms, so every root has one known
// replacement. Three wide levels make three batches, and the top level reads the
// cuts of a level whose slots were filled after the first level expired.
void rewrite_with_recycled_cuts() {
  constexpr unsigned kBlocks = 8192;
  Aig graph = Aig::with_inputs(4 * kBlocks);
  for (unsigned i = 0; i < kBlocks; ++i) {
    const auto a = graph.pi_lit(4 * i), b = graph.pi_lit(4 * i + 1);
    const auto c = graph.pi_lit(4 * i + 2), d = graph.pi_lit(4 * i + 3);
    const auto either = [&](Lit x, Lit y) {
      return lit_not(graph.add_and(lit_not(graph.add_and(x, y)),
                                   lit_not(graph.add_and(x, lit_not(y)))));
    };
    graph.add_po(graph.add_and(either(a, b), either(c, d)));
  }
  const auto canonical = canonicalize(graph);
  CHECK(canonical);
  if (!canonical) return;
  gpu::RewriteEngine engine;
  const auto rewritten = engine.round(*canonical, depth(*canonical));
  CHECK(rewritten);
  if (!rewritten) return;
  CHECK(rewritten->num_ands() == kBlocks);
  std::mt19937_64 rng(7);
  std::vector<std::uint64_t> inputs(graph.num_pis);
  for (unsigned round = 0; round < 4; ++round) {
    for (auto& word : inputs) word = rng();
    CHECK(test::simulate(*rewritten, inputs) == test::simulate(*canonical, inputs));
  }
}

}  // namespace

int main() {
  same_cut_order_after_reuse(8, 300);
  // One warp per node, then the paired-lane kernel, each across several batches.
  same_cut_order_after_reuse(1024, 48);
  same_cut_order_after_reuse(8192, 8);
  uncovered_schedule_is_rejected();
  rewrite_with_recycled_cuts();
  return test::finish("test_alap_schedule");
}
