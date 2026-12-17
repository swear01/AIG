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
  // The test downloads whole planes. Poison unused slots and future
  // locations without overwriting the PI mapping or the free-slot ring.
  CHECK(cudaMemset(plan.place + graph.first_and(), 0xff,
                   graph.num_ands() * sizeof(NodeId)) == cudaSuccess);
  CHECK(cudaMemset(plan.pool.data(), 0xff, cuts.size() * sizeof(cuts[0])) == cudaSuccess);
  CHECK(cudaMemset(plan.pool.data() + cuts.size() * sizeof(cuts[0]) / sizeof(unsigned) + 1,
                   0xff, plan.capacity * sizeof(unsigned)) == cudaSuccess);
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

// Independently searched cuts are stored one chunk of roots at a time. The chunk is what
// the device keeps resident, so the table holds neither the inputs nor the whole graph, and
// the cuts of each batch are those of the full-table search.
void independent_cuts_in_chunks() {
  gpu::detail::DeviceFill fill;
  CHECK(gpu::detail::device_fill(fill));
  constexpr unsigned kWidth = 1024;
  // More than two chunks of roots, so the pass takes at least three batches.
  const unsigned layers = 5 * fill.resident_threads / (2 * kWidth) + 2;
  const auto graph = ladder(kWidth, layers);
  gpu::DeviceAig device;
  gpu::DeviceAnalysis analysis;
  gpu::DeviceCutSet full;
  CutSet reference;
  CHECK(gpu::upload_resident(graph, device));
  CHECK(gpu::analyze_resident(device, analysis));
  CHECK(gpu::prepare_schedule(device, analysis, nullptr, false));
  CHECK(gpu::enumerate_resident(device, analysis, full, nullptr, gpu::CutSeedPeriod::one));
  const auto status = gpu::download(full, reference);
  CHECK(status);
  if (!status) return;

  gpu::detail::AlapCuts plan;
  CHECK(plan.prepare_independent(device.view(), nullptr));
  const auto ands = graph.num_ands();
  CHECK(plan.independent && plan.batches.size() > 3);
  CHECK(plan.begin.front() == 0 && plan.begin.back() == ands);
  // Each root holds kMaxCutsPerNode - 1 packed cuts and a count.
  const std::size_t root_bytes = ((kMaxCutsPerNode - 1) * sizeof(gpu::detail::PackedCut) +
                                  sizeof(std::uint32_t));
  CHECK(plan.pool.bytes() == root_bytes * plan.capacity);
  // The last batch may leave some slots unused, but the test reads them all.
  CHECK(cudaMemset(plan.pool.data(), 0xff, plan.pool.bytes()) == cudaSuccess);
  CHECK(plan.capacity <= fill.resident_threads);
  CHECK(plan.pool.bytes() * 2 < full.bytes());
  const auto stride = plan.capacity;
  std::vector<unsigned> counts(stride);
  std::vector<gpu::detail::PackedCut> cuts(std::size_t{stride} * (kMaxCutsPerNode - 1));
  const auto copy = [](auto& dst, const auto* src) {
    return cudaMemcpy(dst.data(), src, dst.size() * sizeof(dst[0]), cudaMemcpyDeviceToHost) ==
           cudaSuccess;
  };
  for (std::size_t batch = 1; batch < plan.batches.size(); ++batch) {
    const auto first = plan.batches[batch - 1], next = plan.batches[batch];
    CHECK(plan.enumerate(device.view(), analysis.view(), first, next, nullptr));
    CHECK(copy(counts, plan.cuts.count));
    CHECK(copy(cuts, reinterpret_cast<const gpu::detail::PackedCut*>(plan.cuts.leaves)));
    for (auto i = 0u; i < plan.begin[next] - plan.begin[first]; ++i) {
      const auto expected = reference.of(plan.root_base(first) + i);
      CHECK(counts[i] == expected.size());
      for (std::size_t slot = 1; slot < expected.size() && counts[i] == expected.size(); ++slot) {
        const auto& cut = cuts[std::size_t{i} * (kMaxCutsPerNode - 1) + slot - 1];
        CHECK(((cut.meta >> 26) & 7u) == expected[slot].size);
        CHECK((cut.meta & 0xffffu) == expected[slot].truth);
        for (unsigned l = 0; l < kMaxCutLeaves; ++l)
          CHECK(cut.leaves[l] == expected[slot].leaves[l]);
      }
    }
  }
}

}  // namespace

int main() {
  // Each batch spans up to the device's evaluator width, so size the graphs to take several.
  gpu::detail::DeviceFill fill;
  CHECK(gpu::detail::device_fill(fill));
  const auto layers = [&](unsigned width) { return 3 * fill.evaluator_roots() / width + 2; };
  // Narrow levels fused into one batch, then one warp per node, then four nodes per warp.
  same_cut_order_after_reuse(8, layers(8));
  same_cut_order_after_reuse(1024, layers(1024));
  same_cut_order_after_reuse(8193, layers(8193));
  uncovered_schedule_is_rejected();
  rewrite_with_recycled_cuts();
  independent_cuts_in_chunks();
  return test::finish("test_alap_schedule");
}
