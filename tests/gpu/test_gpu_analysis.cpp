#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "gpu/analysis.hpp"
#include "test_util.hpp"

namespace {

using namespace aig;

constexpr std::uint16_t kVariableTruth[] = {0xAAAA, 0xCCCC, 0xF0F0, 0xFF00};

bool check_gpu(const std::expected<void, std::string>& result, const char* step) {
  if (result) return true;
  std::println(stderr, "{}: {}", step, result.error());
  ++test::g_failures;
  return false;
}

bool depends_on(std::uint16_t truth, unsigned variable) {
  const unsigned high = truth & kVariableTruth[variable];
  const unsigned low = truth & (0xFFFFu ^ kVariableTruth[variable]);
  return low != (high >> (1u << variable));
}

std::vector<std::vector<std::uint8_t>> simulate(const Aig& g) {
  auto rows = std::vector(1u << g.num_pis, std::vector<std::uint8_t>(g.num_nodes()));
  for (unsigned row = 0; row < rows.size(); ++row) {
    auto& bits = rows[row];
    for (NodeId id = 1; id <= g.num_pis; ++id) bits[id] = (row >> (id - 1)) & 1;
    auto value = [&](Lit lit) { return bits[lit_id(lit)] ^ lit_is_complement(lit); };
    for (NodeId id = g.first_and(); id < g.num_nodes(); ++id)
      bits[id] = value(g.fanin0[id]) & value(g.fanin1[id]);
  }
  return rows;
}

// For read-once trees, force the cut leaves independently and evaluate the
// cone below the root over all 16 patterns without composing fanin cuts.
std::uint16_t independent_truth(const Aig& g, const Cut& cut, NodeId id) {
  for (unsigned i = 0; i < cut.size; ++i)
    if (cut.leaves[i] == id) return kVariableTruth[i];
  if (!g.is_and(id)) {
    CHECK(id == 0);
    return 0;
  }
  auto value = [&](Lit lit) {
    return independent_truth(g, cut, lit_id(lit)) ^
           (lit_is_complement(lit) ? 0xFFFFu : 0u);
  };
  return static_cast<std::uint16_t>(value(g.fanin0[id]) & value(g.fanin1[id]));
}

void validate_cuts(const Aig& g, const Analysis& analysis, const CutSet& cuts,
                   bool read_once_tree) {
  CHECK(cuts.begin.size() == g.num_nodes() + 1);
  if (cuts.begin.size() != g.num_nodes() + 1) return;
  CHECK(cuts.begin.front() == 0 && cuts.begin.back() == cuts.cuts.size());
  if (cuts.begin.front() != 0 || cuts.begin.back() != cuts.cuts.size() ||
      !std::is_sorted(cuts.begin.begin(), cuts.begin.end())) {
    CHECK(false);
    return;
  }

  const auto rows = simulate(g);
  std::vector<bool> in_cone(g.num_nodes());
  for (NodeId id = 0; id < g.num_nodes(); ++id) {
    const auto node_cuts = cuts.of(id);
    CHECK(!node_cuts.empty() && node_cuts.size() <= kMaxCutsPerNode);
    if (node_cuts.empty()) continue;
    const Cut& trivial = node_cuts.front();
    if (id == 0) {
      CHECK(node_cuts.size() == 1 && trivial.size == 0 && trivial.truth == 0);
    } else {
      CHECK(trivial.size == 1 && trivial.leaves[0] == id && trivial.truth == 0xAAAA);
      if (g.is_pi(id)) CHECK(node_cuts.size() == 1);
    }

    std::fill(in_cone.begin(), in_cone.end(), false);
    in_cone[id] = true;
    for (NodeId n = id + 1; n-- > g.first_and();) {
      if (!in_cone[n]) continue;
      in_cone[lit_id(g.fanin0[n])] = true;
      in_cone[lit_id(g.fanin1[n])] = true;
    }
    for (std::size_t slot = 0; slot < node_cuts.size(); ++slot) {
      const Cut& cut = node_cuts[slot];
      CHECK(cut.size <= kMaxCutLeaves);
      if (cut.size > kMaxCutLeaves) continue;
      const auto leaves = std::span(cut.leaves).first(cut.size);
      bool valid = true;
      for (const NodeId leaf : leaves) {
        if (leaf == 0 || leaf > id || (slot != 0 && leaf == id) || !in_cone[leaf]) valid = false;
      }
      CHECK(valid);
      if (!valid) continue;
      CHECK(std::adjacent_find(leaves.begin(), leaves.end(), std::greater_equal{}) == leaves.end());
      CHECK(std::all_of(cut.leaves.begin() + cut.size, cut.leaves.end(),
                        [](NodeId leaf) { return leaf == 0; }));
      for (unsigned i = 0; i < kMaxCutLeaves; ++i)
        CHECK(depends_on(cut.truth, i) == (i < cut.size));

      // Support-minimized cuts in reconvergent cones can have correlated
      // leaves, so use actual graph assignments for those cones.
      const bool truth_matches = std::all_of(rows.begin(), rows.end(), [&](const auto& bits) {
        unsigned pattern = 0;
        for (unsigned i = 0; i < cut.size; ++i) pattern |= unsigned{bits[leaves[i]]} << i;
        return bits[id] == ((cut.truth >> pattern) & 1u);
      });
      if (!truth_matches)
        std::println(stderr, "truth mismatch at node {} cut {}", id, slot);
      CHECK(truth_matches);
      if (read_once_tree) CHECK(cut.truth == independent_truth(g, cut, id));

      std::uint64_t sum = 0;
      unsigned ones = 0;
      for (const NodeId leaf : leaves) {
        sum += analysis.fanout[leaf];
        ones += analysis.fanout[leaf] == 1;
      }
      const auto expected_value = cut.size < 2 ? 1001 :
          ones == 4 ? 1 : std::min<std::uint64_t>(sum, 1000);
      CHECK(cut.value == expected_value);

      if (slot == 0) continue;
      for (std::size_t other = 1; other < node_cuts.size(); ++other) {
        const Cut& candidate = node_cuts[other];
        if (other == slot || candidate.size > cut.size) continue;
        CHECK(!std::includes(leaves.begin(), leaves.end(), candidate.leaves.begin(),
                             candidate.leaves.begin() + candidate.size));
      }
    }
  }
}

// Repeated destinations in both fanin positions, followed by a partial warp.
// Grouping contributions must preserve each edge and the deepest output.
Aig shared_inputs() {
  Aig g = Aig::with_inputs(4);
  const auto a = g.pi_lit(0), b = g.pi_lit(1);
  const auto inner = g.add_and(a, b);
  for (unsigned i = 0; i < 67; ++i) {
    const auto other = i % 3 ? a : g.pi_lit(2);
    g.add_po(g.add_and(inner, other));
  }
  g.add_po(g.add_and(inner, inner));
  g.add_po(g.add_and(g.pos.back(), g.pi_lit(3)));
  g.add_po(inner);
  g.add_po(inner);
  return g;
}

Aig tree8() {
  Aig g = Aig::with_inputs(8);
  std::array<Lit, 4> level{};
  for (unsigned i = 0; i < level.size(); ++i)
    level[i] = g.add_and(g.pi_lit(2 * i), g.pi_lit(2 * i + 1));
  const Lit left = g.add_and(level[0], level[1]);
  const Lit right = g.add_and(level[2], level[3]);
  const Lit root = g.add_and(left, right);
  g.add_po(root);
  g.add_po(root);
  g.add_po(left);
  g.add_po(right);
  return g;
}

Aig reductions() {
  Aig g = Aig::with_inputs(2);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1);
  const Lit p = g.add_and(a, b), q = g.add_and(a, lit_not(b));
  const Lit not_a = g.add_and(lit_not(p), lit_not(q));
  g.add_po(not_a);
  g.add_po(g.add_and(p, q));
  g.add_po(g.add_and(b, kLitTrue));
  g.add_po(g.add_and(a, kLitFalse));
  g.add_po(g.add_and(a, a));
  g.add_po(g.add_and(lit_not(not_a), lit_not(p)));
  g.add_po(kLitTrue);
  g.add_and(p, kLitTrue);  // dangling
  return g;
}

Aig mixed_layers() {
  Aig g = Aig::with_inputs(2);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1);
  for (unsigned i = 0; i < 129; ++i) g.add_and(a, b);
  Lit chain = g.add_and(make_lit(g.num_nodes() - 1), a);
  for (unsigned i = 0; i < 257; ++i) chain = g.add_and(chain, a);
  g.add_po(chain);
  return g;
}

Aig wide_cuts() {
  Aig g = Aig::with_inputs(4);
  const Lit a = g.pi_lit(0), b = g.pi_lit(1), c = g.pi_lit(2), d = g.pi_lit(3);
  const Lit ab = g.add_and(a, b);
  const Lit right[] = {ab, g.add_and(a, lit_not(b)), g.add_and(c, d), g.add_and(a, c)};
  for (unsigned i = 0; i < 1027; ++i) g.add_po(g.add_and(ab, right[i % 4]));
  return g;
}

// Four nodes share a warp. Include a partial last warp and interleave
// reconvergent pairs, constants and cancellations with four-leaf cuts.
Aig very_wide_level() {
  constexpr unsigned kInputs = 12, kWidth = 9001;  // simulate() cost is 2^kInputs rows
  Aig g = Aig::with_inputs(kInputs);
  std::vector<Lit> low;
  for (unsigned i = 0; i < kInputs; ++i)
    for (unsigned j = i + 1; j < kInputs; ++j)
      low.push_back(g.add_and(g.pi_lit(i), lit_not_cond(g.pi_lit(j), (i + j) & 1u)));
  const std::size_t low_count = low.size();
  for (unsigned i = 0; i < kWidth; ++i) {
    const Lit x = low[i % low_count];
    if (i % 8 == 0) {
      g.add_po(g.add_and(x, lit_not(x)));
      continue;
    }
    const Lit y = i % 8 == 1 ? kLitTrue : low[(i / low_count + i % low_count * 5 + 1) % low_count];
    g.add_po(g.add_and(lit_not_cond(x, i & 1u), lit_not_cond(y, (i >> 1) & 1u)));
  }
  return g;
}

Aig chain_layers(unsigned length) {
  Aig g = reductions();
  Lit chain = g.pos[0];
  for (unsigned i = 0; i < length; ++i) {
    chain = g.add_and(lit_not(chain), g.pi_lit(i % 2));
  }
  g.add_po(chain);
  return g;
}

enum class CutPath { uploaded, resident, seeded, device_schedule };

bool check_snapshot(const Aig& g, gpu::DeviceAig& graph, gpu::DeviceAnalysis& analysis,
                    gpu::DeviceCutSet& cuts, Analysis& host_analysis, CutSet& host_cuts,
                    cudaStream_t stream, bool read_once_tree = false,
                    CutPath path = CutPath::uploaded) {
  const bool resident = path != CutPath::uploaded;
  const auto upload = resident ? gpu::upload_resident : gpu::upload;
  const auto analyze_on_device = [resident](const gpu::DeviceAig& g, gpu::DeviceAnalysis& out,
                                            cudaStream_t on) {
    return resident ? gpu::analyze_resident(g, out, on) : gpu::analyze(g, out, on);
  };
  if (!check_gpu(upload(g, graph, stream), "upload") ||
      !check_gpu(analyze_on_device(graph, analysis, stream), "analyze")) return false;
  if (path == CutPath::device_schedule &&
      !check_gpu(gpu::prepare_schedule(graph, analysis, stream), "prepare schedule")) return false;
  const auto seeds = path == CutPath::seeded ? gpu::CutSeedPeriod::four : gpu::CutSeedPeriod::none;
  const auto enumerated = path == CutPath::resident || path == CutPath::seeded
      ? gpu::enumerate_resident(graph, analysis, cuts, stream, seeds)
      : gpu::enumerate_cuts(graph, analysis, cuts, stream);
  if (!check_gpu(enumerated, "enumerate_cuts") ||
      !check_gpu(gpu::download(analysis, host_analysis, stream), "download analysis") ||
      !check_gpu(gpu::download(cuts, host_cuts, stream), "download cuts")) return false;

  Analysis reference;
  analyze(g, reference);
  CHECK(host_analysis.fanout == reference.fanout);
  CHECK(host_analysis.level == reference.level);
  CHECK(host_analysis.rev_level == reference.rev_level);
  CHECK(host_analysis.depth == reference.depth);
  validate_cuts(g, reference, host_cuts, read_once_tree);
  return host_cuts.begin.size() == g.num_nodes() + 1 && test::g_failures == 0;
}

bool has_cut(std::span<const Cut> cuts, std::initializer_list<NodeId> leaves,
             std::uint16_t truth) {
  return std::any_of(cuts.begin(), cuts.end(), [&](const Cut& cut) {
    return cut.size == leaves.size() && cut.truth == truth &&
           std::equal(leaves.begin(), leaves.end(), cut.leaves.begin());
  });
}

}  // namespace

int main() {
  cudaStream_t stream = nullptr;
  if (const cudaError_t status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
      status != cudaSuccess) {
    std::println(stderr, "cudaStreamCreateWithFlags: {}", cudaGetErrorString(status));
    return 1;
  }
  {
    gpu::DeviceAig graph;
    gpu::DeviceAnalysis analysis;
    gpu::DeviceCutSet cuts;
    Analysis host_analysis;
    CutSet host_cuts;
    auto check = [&](const Aig& g, bool read_once_tree = false) {
      return check_snapshot(g, graph, analysis, cuts, host_analysis, host_cuts, stream,
                            read_once_tree);
    };

    check(Aig::with_inputs(0));
    const Aig tree = tree8();
    if (check(tree, true)) {
      const auto root_cuts = host_cuts.of(lit_id(tree.pos.front()));
      CHECK(root_cuts.size() == kMaxCutsPerNode);
      CHECK(has_cut(root_cuts, {13, 14}, 0x8888));
      CHECK(!has_cut(root_cuts, {9, 10, 11, 12}, 0x8000));  // value 1, evicted
    }
    const Aig reductions_graph = reductions();
    if (check(reductions_graph)) {
      CHECK(has_cut(host_cuts.of(lit_id(reductions_graph.pos[0])), {1}, 0x5555));
      CHECK(has_cut(host_cuts.of(lit_id(reductions_graph.pos[1])), {}, 0));
      CHECK(has_cut(host_cuts.of(lit_id(reductions_graph.pos[2])), {2}, 0xAAAA));
      CHECK(has_cut(host_cuts.of(lit_id(reductions_graph.pos[3])), {}, 0));
    }
    std::mt19937_64 rng(42);
    for (unsigned trial = 0; trial < 24; ++trial) {
      if (check(test::random_aig(rng, 2 + rng() % 6, 8 + 2 * trial, trial % 5))) continue;
      std::println(stderr, "random trial {}", trial);
      break;
    }
    check(mixed_layers());
    check(wide_cuts());
    check(very_wide_level());
    if (check_gpu(gpu::upload(tree, graph, stream), "replace GPU graph")) {
      CHECK(!gpu::enumerate_cuts(graph, analysis, cuts, stream));
    }
    check(Aig::with_inputs(0));  // shrink all reused buffers

    CutSet host_input;
    auto check_host_upload = [&](const Aig& g) {
      if (!check_gpu(gpu::upload(g, graph, stream), "upload graph for host cuts")) return;
      Analysis reference;
      analyze(g, reference);
      enumerate_cuts(g, reference, host_input);
      if (!check_gpu(gpu::upload_cuts(graph, host_input, cuts, stream), "upload host cuts") ||
          !check_gpu(gpu::download(cuts, host_cuts, stream), "download host cuts")) return;
      validate_cuts(g, reference, host_cuts, false);
    };
    const Aig deep = chain_layers(1200);
    check_host_upload(deep);
    if (test::g_failures == 0) {
      const auto first_and = deep.first_and();
      CHECK(host_input.of(first_and).size() == 2);
      if (host_input.of(first_and).size() == 2) {
        auto& cut = host_input.cuts[host_input.begin[first_and] + 1];
        CHECK(cut.size == 2);
        std::swap(cut.leaves[0], cut.leaves[1]);
        CHECK(!gpu::upload_cuts(graph, host_input, cuts, stream));
        std::swap(cut.leaves[0], cut.leaves[1]);
        cut.leaves[2] = 1;
        CHECK(!gpu::upload_cuts(graph, host_input, cuts, stream));
        cut.leaves[2] = 0;
        cut.leaves[1] = first_and;
        CHECK(!gpu::upload_cuts(graph, host_input, cuts, stream));
      }
    }
    check_host_upload(Aig::with_inputs(0));  // shrink reused upload staging
    host_input.begin.back() = 0;
    CHECK(!gpu::upload_cuts(graph, host_input, cuts, stream));

    auto check_resident = [&](const Aig& g, bool read_once_tree = false) {
      return check_snapshot(g, graph, analysis, cuts, host_analysis, host_cuts, stream,
                            read_once_tree, CutPath::resident);
    };
    check_resident(tree, true);
    check_resident(shared_inputs());
    check_resident(deep);
    check_snapshot(deep, graph, analysis, cuts, host_analysis, host_cuts, stream,
                   false, CutPath::seeded);
    check_snapshot(chain_layers(320), graph, analysis, cuts, host_analysis, host_cuts, stream,
                   false, CutPath::seeded);
    check_resident(wide_cuts());
    check_snapshot(wide_cuts(), graph, analysis, cuts, host_analysis, host_cuts, stream,
                   false, CutPath::device_schedule);
    check_resident(Aig::with_inputs(0));
    // The resident upload checks the order and measures the depth on the device.
    for (const Aig& measured : {tree, deep, chain_layers(40000), wide_cuts(), Aig::with_inputs(0)}) {
      if (check_gpu(gpu::upload_resident(measured, graph, stream), "measure resident graph"))
        CHECK(graph.depth() == depth(measured));
    }
    {
      std::array<Aig, 3> unordered{chain_layers(40000), tree, tree};
      unordered[0].fanin0[unordered[0].num_nodes() - 2] = make_lit(unordered[0].num_nodes() - 1);
      unordered[1].fanin0[1] = unordered[1].fanin0[unordered[1].first_and()];
      unordered[2].add_po(make_lit(unordered[2].num_nodes() + 3));
      for (const Aig& rejected : unordered) {
        const auto expected = check_topological(rejected);
        const auto uploaded = gpu::upload_resident(rejected, graph, stream);
        CHECK(!expected && !uploaded && uploaded.error() == expected.error().message);
        CHECK(graph.view().node_count == 0 && graph.depth() == 0);
      }
    }
    if (check_gpu(gpu::upload_resident(tree, graph, stream), "replace resident graph")) {
      CHECK(!gpu::enumerate_resident(graph, analysis, cuts, stream));
      CHECK(!gpu::prepare_schedule(graph, analysis, stream));
    }

    gpu::detail::WordBuffer grown;
    constexpr std::size_t kFirst = 8u << 20;
    constexpr std::size_t kSecond = 16u << 20;
    if (check_gpu(grown.reserve_released(kFirst), "reserve released")) {
      const auto held = grown.bytes();
      CHECK(check_gpu(grown.reserve_released(kFirst / 2), "reuse released capacity"));
      CHECK(grown.bytes() == held);
      CHECK(check_gpu(grown.reserve_released(kSecond), "grow released"));
      CHECK(grown.bytes() == kSecond * sizeof(std::uint32_t));
    }
  }
  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
  return test::finish("test_gpu_analysis");
}
