// Exercise candidate evaluation through the same round used by the CLI.
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <optional>
#include <queue>
#include <random>
#include <span>
#include <string_view>
#include <cuda_runtime_api.h>

#include "aig/canon.hpp"
#include "gpu/rewrite.hpp"
#include "rwr/rwr.hpp"
#include "commit.cuh"
#include "internal.cuh"
#include "test_util.hpp"

namespace {

using namespace aig;

// Compile the generated data on the host too, to check the device's packed format.
namespace resident_library {
#include "depth_library.inc"
}

void expanded_library_truths() {
  constexpr std::size_t first = rwr::kSubgraphFirstNode;
  const auto& words = resident_library::kResidentDeviceGraphs;
  const auto* const records = words + rwr::kNumClasses + 1;
  const auto* const edges = records + resident_library::kResidentGraphCount;
  CHECK(words[rwr::kNumClasses] == resident_library::kResidentGraphCount);
  unsigned added_classes = 0;
  for (unsigned cls = 0; cls < rwr::kNumClasses; ++cls) {
    const auto abc = rwr::class_subgraphs(static_cast<std::uint8_t>(cls));
    const auto count = words[cls + 1] - words[cls];
    added_classes += abc.empty() && count != 0;
    if (rwr::class_truth(static_cast<std::uint8_t>(cls)) == 0x035f) {
      CHECK(count == abc.size());
      for (unsigned i = 0; i < count && i < abc.size(); ++i) {
        const auto record = records[words[cls] + i];
        CHECK((record >> 24) == abc[i].root);
        CHECK(((record >> 16) & 0xffu) == abc[i].nodes.size());
        for (unsigned j = 0; j < abc[i].nodes.size(); ++j) {
          const auto& node = abc[i].nodes[j];
          CHECK(edges[(record & 0xffffu) + j] == (unsigned{node.lit0} | (unsigned{node.lit1} << 8)));
        }
      }
    }
    for (auto i = words[cls]; i < words[cls + 1]; ++i) {
      const auto record = records[i];
      const auto count = (record >> 16) & 0xffu;
      CHECK(count <= rwr::kMaxSubgraphNodes);
      std::array<unsigned, first + rwr::kMaxSubgraphNodes> values{};
      for (unsigned j = 0; j < rwr::kVarTruth.size(); ++j) values[j + 1] = rwr::kVarTruth[j];
      const auto eval = [&](unsigned lit) {
        return values[lit >> 1] ^ ((lit & 1u) ? 0xffffu : 0u);
      };
      for (unsigned j = 0; j < count; ++j) {
        const auto edge = edges[(record & 0xffffu) + j];
        const auto a = edge & 0xffu, b = edge >> 8;
        CHECK((a >> 1) < first + j && (b >> 1) < first + j);
        values[first + j] = eval(a) & eval(b);
      }
      CHECK(eval(record >> 24) == rwr::class_truth(static_cast<std::uint8_t>(cls)));
    }
  }
  CHECK(added_classes == 87);
}

Result<Aig> check_round(gpu::RewriteEngine& engine, const Aig& graph,
                        std::uint32_t max_depth, gpu::RoundStats* stats = nullptr,
                        bool allow_zero_gain = false) {
  auto rewritten = engine.round(graph, max_depth, stats, allow_zero_gain);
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
  // The free b&c product is at the root's level, so it still costs one
  // new AND even when the depth bound leaves room to use it.
  auto slack = check_round(engine, *canonical, original_depth + 1);
  CHECK(slack && slack->num_ands() == 4);
}

// Inject winners whose joint depth or dependencies cannot be obtained by
// rewriting one root at a time. These tests exercise the commit policy itself.
void device_commit_policy() {
  const auto run = [](const Aig& graph, std::span<const gpu::ReplacementRecord> records,
                      unsigned bound, gpu::detail::DepthRetry mode,
                      std::string_view expected_error = {}, gpu::detail::RankedCommit* ranked = nullptr,
                      std::vector<std::uint32_t>* info = nullptr,
                      std::span<const std::uint8_t> found = {}, bool root_order = false) {
    gpu::DeviceAig source;
    gpu::DeviceAnalysis analysis;
    gpu::detail::WordBuffer selected, scratch, scan, output, device_info, device_found;
    gpu::detail::CommitResult result;
    if (info) info->clear();
    if (!gpu::upload_resident(graph, source) || !gpu::analyze_resident(source, analysis)) {
      CHECK(false);
      return std::pair{result, Aig{}};
    }
    std::vector<std::uint32_t> index(graph.num_nodes());
    for (unsigned i = 0; i < records.size(); ++i) index[records[i].match.root] = i + 1;
    const auto words = records.size_bytes() / sizeof(std::uint32_t);
    if (!selected.reserve(2 + index.size() + words)) {
      CHECK(false);
      return std::pair{result, Aig{}};
    }
    const auto count = static_cast<std::uint32_t>(records.size());
    const std::uint32_t counts[] = {count, count};
    auto* data = selected.data();
    auto* replacements = reinterpret_cast<gpu::ReplacementRecord*>(data + 2 + index.size());
    CHECK(cudaMemcpy(data, counts, sizeof(counts), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(data + 2, index.data(), index.size() * sizeof(index[0]),
                     cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(replacements, records.data(), records.size_bytes(),
                     cudaMemcpyHostToDevice) == cudaSuccess);
    gpu::AigView view;
    const std::uint8_t* marks = nullptr;
    if (!found.empty()) {
      CHECK(found.size() == graph.num_nodes() && device_found.reserve((found.size() + 3) / 4));
      CHECK(cudaMemcpy(device_found.data(), found.data(), found.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
      marks = reinterpret_cast<const std::uint8_t*>(device_found.data());
    }
    auto status = gpu::detail::commit_device(source.view(), analysis.view(),
        {data, data + 1, replacements, data + 2}, source.depth(), bound, mode, scratch, scan, output,
        view, result, ranked, nullptr, {info ? &device_info : nullptr, marks}, root_order);
    if (!expected_error.empty()) {
      CHECK(!status && status.error() == expected_error);
      return std::pair{result, Aig{}};
    }
    CHECK(status);
    if (!status || !view.node_count || result.unresolved || result.depth > bound)
      return std::pair{result, Aig{}};
    if (info && result.has_info) {
      info->resize(view.node_count);
      CHECK(cudaMemcpy(info->data(), device_info.data(), info->size() * sizeof(std::uint32_t),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    }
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
  const auto [filtered, shallow] = run(graph, deeper, 2, DepthRetry::budget);
  CHECK(filtered.depth == 2 && filtered.committed == 1 && shallow.num_ands() == 2);

  {
    // Inject a merge to a deeper equivalent node, so root-order compaction must reject
    // the rebuild before it sorts keys for the over-depth outputs.
    Aig merges = Aig::with_inputs(4);
    const auto d = merges.pi_lit(3);
    const auto ab = merges.add_and(a, b);
    const auto left = merges.add_and(merges.add_and(a, c), b);
    const auto right = merges.add_and(merges.add_and(a, lit_not(c)), b);
    const auto equivalent = lit_not(merges.add_and(lit_not(left), lit_not(right)));
    merges.add_po(merges.add_and(ab, d));
    merges.add_po(equivalent);
    const auto bound = depth(merges);
    const gpu::ReplacementRecord merge{{lit_id(ab), 1, bound, 0, 0}, equivalent, 0, {}};
    (void)run(merges, std::span{&merge, 1}, bound, DepthRetry::none,
              "GPU root order exceeds depth bound", nullptr, nullptr, {}, true);
  }

  {
    // Root order numbers a level by the lowest old node each new node stands for. Here a
    // deeper node with a low ID merges into a shallower one with a higher ID, so the
    // survivor's own ID and the lowest old ID it stands for disagree. The ranked parallel
    // commit and the tile commit must number the result the same way.
    Aig merges = Aig::with_inputs(5);
    const auto d = merges.pi_lit(3), e = merges.pi_lit(4);
    const auto ab = merges.add_and(a, b);
    const auto chain = merges.add_and(merges.add_and(ab, c), d);  // level 3, low ID
    const auto other = merges.add_and(merges.add_and(c, d), merges.add_and(a, e));  // level 2
    const auto tree = merges.add_and(ab, merges.add_and(c, d));  // level 2, high ID
    merges.add_po(chain);
    merges.add_po(other);
    merges.add_po(merges.add_and(tree, lit_not(e)));
    const auto bound = depth(merges);
    const gpu::ReplacementRecord merge{{lit_id(chain), 2, 2, 0, 0}, tree, 0, {}};
    const auto [tiled, by_tile] = run(merges, std::span{&merge, 1}, bound, DepthRetry::none, {},
                                      nullptr, nullptr, {}, true);
    gpu::detail::RankedCommit ranked;
    ranked.enabled = true;
    const auto [parallel, by_rank] = run(merges, std::span{&merge, 1}, bound, DepthRetry::none,
                                         {}, &ranked, nullptr, {}, true);
    CHECK(tiled.committed == 1 && !tiled.ranked);
    CHECK(parallel.committed == 1 && parallel.ranked);
    CHECK(by_rank == by_tile);
  }

  {
    // The words the first follow-up round starts from: which nodes are new, which stand
    // for a replaced root, the fanout each kept node had, and the roots to evaluate again.
    using namespace gpu::detail;
    auto follow = Aig::with_inputs(5);
    const auto d = follow.pi_lit(3), e = follow.pi_lit(4);
    const auto positive = follow.add_and(a, b);
    const auto negative = follow.add_and(a, lit_not(b));
    const auto not_a = follow.add_and(lit_not(positive), lit_not(negative));
    const auto changed = follow.add_and(not_a, c);
    const auto downstream = follow.add_and(changed, d);
    const auto independent = follow.add_and(b, e);
    for (const auto po : {changed, downstream, independent}) follow.add_po(po);
    const gpu::ReplacementRecord simplify{{lit_id(not_a), 3, 0, 0, 0}, lit_not(a), 0, {}};
    std::vector<std::uint8_t> found(follow.num_nodes());
    found[lit_id(independent)] = found[lit_id(not_a)] = 1;
    std::vector<std::uint32_t> info;
    const auto bound = depth(follow);
    const auto [result, next] =
        run(follow, std::span{&simplify, 1}, bound, DepthRetry::none, {}, nullptr, &info, found);
    CHECK(result.has_info && result.committed == 1 && result.depth <= bound);
    CHECK(next.num_ands() == 3 && next.num_pos() == 3 && info.size() == next.num_nodes());
    if (next.num_pos() == 3 && info.size() == next.num_nodes()) {
      const auto fanout = [&](Lit lit) { return info[lit_id(lit)] >> kInfoFanoutShift; };
      const auto flags = [&](Lit lit) { return info[lit_id(lit)] & 0xffu; };
      // The users of the replaced root read input a now.
      CHECK(flags(a) == (kInfoSame | kInfoTarget) && fanout(a) == 2);
      CHECK(flags(b) == kInfoSame && fanout(b) == 3);
      CHECK(flags(next.pos[0]) == kInfoSame && fanout(next.pos[0]) == 2);
      CHECK(flags(next.pos[1]) == kInfoSame);
      // The root that kept its place carries its candidate; the replaced one does not.
      CHECK(flags(next.pos[2]) == (kInfoSame | kInfoCarry) && fanout(next.pos[2]) == 1);
    }
    const auto again = canonicalize(next);
    CHECK(again && *again == next);
  }

  {
    gpu::detail::WordBuffer scratch, scan, output;
    gpu::AigView view;
    gpu::detail::CommitResult result;
    const auto empty = gpu::detail::commit_device({}, {}, {}, 0, 0, DepthRetry::none,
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
  const auto add_deep_tail = [&](Lit tail) {
    for (unsigned i = 0; i < 1030; ++i)
      tail = lit_not(graph.add_and(tail, i % 2 ? a : b));
    graph.add_po(tail);
  };
  add_deep_tail(c);
  const auto [deep_cycle, repaired] = run(graph, cycle, depth(graph), DepthRetry::none);
  CHECK(deep_cycle.unresolved == 0 && deep_cycle.dropped == 1 && deep_cycle.committed == 1);
  CHECK(repaired.num_ands() > 1030);
  // The ranked commit finds the cycle when it ranks the result. Both
  // replacements name a node above their root, so it rebuilds without them.
  gpu::detail::RankedCommit ranked_cycle;
  std::vector<gpu::detail::CommitTrace> cycle_trace;
  ranked_cycle.enabled = true;
  ranked_cycle.trace = &cycle_trace;
  const auto [parallel_cycle, parallel_repaired] =
      run(graph, cycle, depth(graph), DepthRetry::none, {}, &ranked_cycle);
  CHECK(parallel_cycle.unresolved == 0 && parallel_cycle.dropped == 2 &&
        parallel_cycle.committed == 0 && parallel_cycle.ranked);
  CHECK(parallel_repaired.num_ands() > 1030);
  CHECK(cycle_trace.size() == 2 && !cycle_trace[0].finished && cycle_trace[0].uphill == 2 &&
        cycle_trace[1].finished);
  for (const auto& attempt : cycle_trace) {
    CHECK(attempt.raw0.size() == graph.num_nodes() && attempt.raw1.size() == graph.num_nodes());
    for (NodeId i = 0; i < graph.first_and(); ++i)
      CHECK(attempt.raw0.at(i) == 0 && attempt.raw1.at(i) == 0);
  }
  CHECK_OK(check_canonical(parallel_repaired));

  // Forward alias chains delay both operands of a join and share one fanin.
  graph = Aig::with_inputs(6);
  const auto d = graph.pi_lit(3), e = graph.pi_lit(4), f = graph.pi_lit(5);
  std::vector<gpu::ReplacementRecord> aliases;
  const auto alias_chain = [&](Lit x, Lit y) {
    const auto start = make_lit(graph.num_nodes());
    for (unsigned i = 0; i < 64; ++i) {
      const auto id = lit_id(graph.add_and(x, y));
      aliases.push_back({{id, 0, 1, 0, 0}, make_lit(id + 1), 0, {}});
    }
    graph.add_and(x, y);
    return start;
  };
  const auto lhs = alias_chain(a, b), rhs = alias_chain(c, d);
  graph.add_po(graph.add_and(lhs, rhs));
  graph.add_po(graph.add_and(lhs, e));
  graph.add_po(graph.add_and(lhs, lit_not(e)));

  // Removing the old output cone peels through both arms, but preserves a PO.
  const auto ep = graph.add_and(c, e), eq = graph.add_and(c, lit_not(e));
  const auto rp = graph.add_and(ep, f), rq = graph.add_and(eq, f);
  const auto detached = graph.add_and(lit_not(rp), lit_not(rq));
  const auto cf = graph.add_and(c, f);
  aliases.push_back({{lit_id(detached), 0, 1, 0, 0}, lit_not(cf), 0, {}});
  graph.add_po(detached);
  graph.add_po(cf);
  graph.add_po(cf);
  graph.add_po(ep);

  {
    // A shallow fork waits on the two alias chains and a shared cyclic predecessor.
    auto wide = graph;
    auto mixed = aliases;
    const auto cycle_left = wide.add_and(wide.add_and(a, b), c);
    const auto cycle_right = wide.add_and(a, wide.add_and(b, c));
    const auto via_right = wide.add_and(a, cycle_right);
    const auto via_left = wide.add_and(b, cycle_left);
    mixed.push_back({{lit_id(cycle_left), 0, 3, 0, 0}, via_right, 0, {}});
    const auto fork_left = wide.add_and(via_right, lhs);
    const auto fork_right = wide.add_and(via_right, rhs);
    wide.add_po(wide.add_and(fork_left, fork_right));
    while (wide.num_ands() < 500'000) wide.add_and(kLitFalse, f);
    const auto check_wide_cycle = [&](std::uint32_t original_depth) {
      const auto bound = original_depth + 1;
      auto replacements = mixed;
      const auto output = make_lit(wide.num_nodes());
      replacements.push_back({{lit_id(cycle_right), 0, 3, 0, 0}, output, 1, {kLitTrue, via_left}});
      const auto [wide_result, wide_rebuilt] = run(wide, replacements, bound, DepthRetry::none);
      CHECK(wide_result.unresolved == 0 && wide_result.dropped == 1);
      CHECK(wide_result.committed == replacements.size() - 1 && wide_result.depth <= bound);
      const auto canonical = canonicalize(wide_rebuilt);
      CHECK(canonical && *canonical == wide_rebuilt);
    };
    const auto shallow_depth = depth(wide);
    CHECK(shallow_depth < 8);
    check_wide_cycle(shallow_depth);

    auto reciprocal = aliases;
    reciprocal.push_back({{lit_id(cycle_left), 1, 3, 0, 0}, cycle_right, 0, {}});
    reciprocal.push_back({{lit_id(cycle_right), 2, 3, 0, 0}, cycle_left, 0, {}});
    const auto [pair_result, pair_rebuilt] =
        run(wide, reciprocal, shallow_depth + 1, DepthRetry::none);
    CHECK(pair_result.unresolved == 0 && pair_result.dropped == 1);
    CHECK(pair_result.committed == reciprocal.size() - 1 && pair_result.gain == 1);
    CHECK(pair_rebuilt.num_pos() == wide.num_pos());

    // The same cycle must resolve with an independent, deeper output.
    Lit tail = f;
    for (unsigned i = 0; i < 8; ++i) tail = lit_not(wide.add_and(tail, i % 2 ? a : b));
    wide.add_po(tail);
    const auto deeper_depth = depth(wide);
    CHECK(wide.num_ands() == 500'008 && deeper_depth == 8);
    check_wide_cycle(deeper_depth);
  }

  add_deep_tail(f);
  const auto [resolved, reduced] = run(graph, aliases, depth(graph), DepthRetry::none);
  CHECK(resolved.unresolved == 0 && resolved.dropped == 0 && resolved.committed == aliases.size());
  CHECK(reduced.num_ands() == 1037);

  // A complemented alias and a new local AND make two old users share one key.
  // Their join can only simplify after the structural merge is visible.
  graph = Aig::with_inputs(3);
  const auto positive = graph.add_and(a, b), negative = graph.add_and(a, lit_not(b));
  const auto not_a = graph.add_and(lit_not(positive), lit_not(negative));
  const auto left = graph.add_and(not_a, c), right = graph.add_and(lit_not(a), c);
  const auto contradiction = graph.add_and(left, lit_not(right));
  for (const auto po : {left, lit_not(right), contradiction, not_a, left}) graph.add_po(po);
  add_deep_tail(c);
  const std::array<gpu::ReplacementRecord, 2> merge{{
      {{lit_id(not_a), 3, 0, 0, 0}, lit_not(a), 0, {}},
      {{lit_id(right), 0, 1, 0, 0}, make_lit(graph.num_nodes()), 1, {c, lit_not(a)}},
  }};
  gpu::detail::RankedCommit ranked;
  ranked.enabled = true;
  const auto [merged, normalized] = run(graph, merge, depth(graph), DepthRetry::none, {}, &ranked);
  CHECK(merged.unresolved == 0 && merged.dropped == 0 && merged.committed == merge.size());
  CHECK(merged.ranked && normalized.num_ands() == 1031);
  CHECK(normalized.num_pos() == graph.num_pos() && normalized.pos[0] == lit_not(normalized.pos[1]) &&
        normalized.pos[2] == kLitFalse && normalized.pos[3] == lit_not(a) &&
        normalized.pos[4] == normalized.pos[0]);
  const auto again = canonicalize(normalized);
  CHECK(again && *again == normalized);

  // The later replacement consumes the slack relied on by the earlier one.
  // A compatible deepening replacement on a separate output still fits.
  graph = Aig::with_inputs(5);
  const auto old_bc = graph.add_and(b, c);
  const auto reuse = graph.add_and(old_bc, a);
  const auto later = graph.add_and(a, b), independent = graph.add_and(d, e);
  const auto later_bc = graph.add_and(b, c);
  const auto bc_consumer = graph.add_and(b, later_bc);
  for (Lit lit : {reuse, later, independent, bc_consumer}) graph.add_po(lit);
  const auto new0 = make_lit(graph.num_nodes()), new1 = new0 + 2;
  const std::array<gpu::ReplacementRecord, 4> competing{{
      {{lit_id(reuse), 0, 2, 0, 0}, new0, 1, {later, c}},
      {{lit_id(later), -1, 2, 0, 0}, new1, 2, {a, b, a, new0}},
      {{lit_id(independent), -1, 2, 0, 0}, new1, 2, {d, e, d, new0}},
      // Rebuilding the original fanin can park the rejected root.
      {{lit_id(old_bc), 0, 1, 0, 0}, later_bc, 0, {}},
  }};
  const auto [overflow, ignored] = run(graph, competing, 2, DepthRetry::none);
  CHECK(overflow.depth == 3);
  const auto [budgeted, valid] = run(graph, competing, 2, DepthRetry::budget);
  CHECK(budgeted.depth == 2 && budgeted.committed == 3 && budgeted.gain == -2);
  CHECK(valid.num_ands() == 7);
}

void resident_snapshot() {
  gpu::RewriteEngine engine;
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

void resident_balance(unsigned leaves, unsigned expected_depth) {
  gpu::RewriteEngine engine;
  Aig graph = Aig::with_inputs(leaves + 3);
  Lit long_tree = graph.pi_lit(0);
  for (unsigned i = 1; i < leaves; ++i) long_tree = graph.add_and(long_tree, graph.pi_lit(i));
  const auto short_tree = graph.add_and(graph.add_and(graph.pi_lit(leaves), graph.pi_lit(leaves + 1)),
                                        graph.pi_lit(leaves + 2));
  graph.add_po(lit_not(long_tree));
  graph.add_po(short_tree);
  graph.add_po(graph.add_and(long_tree, lit_not(short_tree)));
  const auto input = canonicalize(graph);
  CHECK_OK(input);
  if (!input) return;

  const auto balanced = engine.balance(&*input, depth(*input), false);
  CHECK(balanced && balanced->depth == expected_depth && balanced->ands == input->num_ands());
  auto output = engine.download();
  CHECK_OK(output);
  if (!output) return;
  CHECK_OK(check_canonical(*output));
  const auto canonical = canonicalize(*output);
  CHECK(canonical && *canonical == *output);
  for (unsigned first : {0u, 64u}) {
    std::vector<std::uint64_t> patterns(graph.num_pis, ~std::uint64_t{0});
    for (unsigned i = first; i < graph.num_pis && i - first < 64; ++i)
      patterns[i] ^= std::uint64_t{1} << (i - first);
    CHECK(test::simulate(*input, patterns) == test::simulate(*output, patterns));
  }

  std::vector<gpu::RoundStats> rounds;
  CHECK_OK(engine.rewrite(nullptr, depth(*input), 1, false, &rounds));
  CHECK(rounds.size() == 1 && rounds.front().upload_ns == 0);
}

// One tree with many leaves of unequal levels, some of them repeated, and one tree that
// holds a literal and its complement.
void wide_balance_tree() {
  gpu::RewriteEngine engine;
  constexpr unsigned kFlat = 300, kDeep = 12;
  Aig graph = Aig::with_inputs(kFlat + 2 * kDeep);
  std::vector<Lit> leaves;
  std::vector<std::uint32_t> levels;
  for (unsigned i = 0; i < kFlat; ++i) {
    leaves.push_back(graph.pi_lit(i));
    levels.push_back(0);
  }
  for (unsigned i = 0; i < kDeep; ++i) {
    // A complemented output keeps each step of this chain out of the wide tree.
    Lit chain = graph.pi_lit(kFlat + i);
    for (unsigned step = 0; step <= i; ++step)
      chain = lit_not(graph.add_and(chain, graph.pi_lit(kFlat + kDeep + step)));
    leaves.push_back(chain);
    levels.push_back(i + 1);
  }
  Lit wide = leaves.front();
  for (std::size_t i = 1; i < leaves.size(); ++i) {
    wide = graph.add_and(wide, leaves[i]);
    if (i % 50 == 0) wide = graph.add_and(wide, leaves[i / 2]);  // a repeated leaf
  }
  Lit contradiction = lit_not(leaves.back());
  for (const auto leaf : leaves) contradiction = graph.add_and(contradiction, leaf);
  graph.add_po(wide);
  graph.add_po(contradiction);
  const auto input = canonicalize(graph);
  CHECK_OK(input);
  if (!input) return;

  // Joining the two earliest terms until one is left gives the least depth.
  std::priority_queue<std::uint32_t, std::vector<std::uint32_t>, std::greater<>> queue(
      levels.begin(), levels.end());
  while (queue.size() > 1) {
    queue.pop();
    const auto later = queue.top();
    queue.pop();
    queue.push(later + 1);
  }
  const auto balanced = engine.balance(&*input, depth(*input), false);
  CHECK(balanced && balanced->depth == queue.top());
  auto output = engine.download();
  CHECK_OK(output);
  if (!output) return;
  CHECK_OK(check_canonical(*output));
  CHECK(output->num_ands() == leaves.size() - 1 + kDeep * (kDeep + 1) / 2);
  CHECK(output->pos.size() == 2 && output->pos[1] == kLitFalse);
  std::uint64_t state = 0x9e3779b97f4a7c15ULL;
  for (unsigned round = 0; round < 8; ++round) {
    std::vector<std::uint64_t> patterns(graph.num_pis);
    for (auto& word : patterns) {
      // Mostly ones, so the wide AND is not always false.
      word = ~std::uint64_t{0};
      for (unsigned bit = 0; bit < 2; ++bit) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        if (round) word &= ~(std::uint64_t{1} << (state >> 58));
      }
    }
    CHECK(test::simulate(*input, patterns) == test::simulate(*output, patterns));
  }
}

// With -l, a pair reused across levels makes one tree a level too deep, so the whole
// rebuild runs again on the same trees. The wide tree must come out the same.
void wide_tree_after_sharing_retry() {
  gpu::RewriteEngine engine;
  constexpr unsigned kWide = 100, kChain = 20;
  Aig graph = Aig::with_inputs(kWide + kChain + 4);
  const auto x = graph.pi_lit(kWide), y = graph.pi_lit(kWide + 1), z = graph.pi_lit(kWide + 2);
  Lit deep = graph.pi_lit(kWide + 3);
  for (unsigned i = 0; i < kChain; ++i)
    deep = lit_not(graph.add_and(deep, graph.pi_lit(kWide + 4 + i)));
  const auto shared = graph.add_and(x, deep);
  const auto late = graph.add_and(graph.add_and(graph.add_and(x, y), z), deep);
  std::vector<Lit> terms;
  for (unsigned i = 0; i < kWide; ++i) terms.push_back(graph.pi_lit(i));
  while (terms.size() > 1) {
    std::vector<Lit> next;
    for (std::size_t i = 0; i + 1 < terms.size(); i += 2)
      next.push_back(graph.add_and(terms[i], terms[i + 1]));
    if (terms.size() % 2) next.push_back(terms.back());
    terms = std::move(next);
  }
  graph.add_po(shared);
  graph.add_po(late);
  graph.add_po(terms.front());
  const auto input = canonicalize(graph);
  CHECK_OK(input);
  if (!input) return;
  const auto bound = depth(*input);
  CHECK(bound == kChain + 1);
  const auto balanced = engine.balance(&*input, bound, true);
  CHECK(balanced && balanced->depth == bound);
  auto output = engine.download();
  CHECK_OK(output);
  if (!output) return;
  CHECK_OK(check_canonical(*output));
  for (unsigned round = 0; round < 3; ++round) {
    std::vector<std::uint64_t> patterns(graph.num_pis, ~std::uint64_t{0});
    for (unsigned i = 0; i < graph.num_pis; ++i) {
      if (round && i % 3 == round) patterns[i] ^= std::uint64_t{1} << (i % 64);
    }
    CHECK(test::simulate(*input, patterns) == test::simulate(*output, patterns));
  }
}

// Trees of many sizes and shapes side by side: one lane builds the small ones, a warp the
// others, and the leaves of the largest are not found by one walk.
void mixed_balance_trees() {
  gpu::RewriteEngine engine;
  constexpr unsigned kInputs = 256;
  Aig graph = Aig::with_inputs(kInputs);
  std::uint64_t state = 0x2545f4914f6cdd1dULL;
  const auto random = [&](std::uint32_t below) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint32_t>(state >> 33) % below;
  };
  // Outputs keep these pairs out of every tree, so they are distinct leaves of level 1.
  std::vector<Lit> pairs;
  for (unsigned i = 0; i < kInputs; ++i) {
    for (unsigned step = 1; step <= 12; ++step) {
      pairs.push_back(lit_not(graph.add_and(graph.pi_lit(i), graph.pi_lit((i + step) % kInputs))));
      graph.add_po(pairs.back());
    }
  }
  std::uint32_t expected_depth = 1;
  const std::vector<unsigned> sizes{2, 3, 31, 32, 33, 34, 63, 64, 65, 66, 96, 97, 1000, 3000,
                                    33, 47, 64, 65, 200, 5, 128, 129, 40, 41, 42, 43, 44, 45};
  for (std::size_t t = 0; t < sizes.size(); ++t) {
    std::vector<Lit> terms;
    const auto start = random(static_cast<std::uint32_t>(pairs.size()));
    for (unsigned i = 0; i < sizes[t]; ++i) terms.push_back(pairs[(start + i) % pairs.size()]);
    Lit tree = terms.front();
    if (t % 3 == 0) {
      for (std::size_t i = 1; i < terms.size(); ++i) tree = graph.add_and(tree, terms[i]);
    } else {
      // Joins neighbours in random order; the last tree standing is the root.
      while (terms.size() > 1) {
        const auto at = random(static_cast<std::uint32_t>(terms.size() - 1));
        terms[at] = graph.add_and(terms[at], terms[at + 1]);
        terms.erase(terms.begin() + at + 1);
      }
      tree = terms.front();
    }
    graph.add_po(t % 2 ? tree : lit_not(tree));
    expected_depth = std::max(expected_depth, 1 + static_cast<std::uint32_t>(
                                                      std::bit_width(sizes[t] - 1)));
  }
  const auto input = canonicalize(graph);
  CHECK_OK(input);
  if (!input) return;
  const auto balanced = engine.balance(&*input, depth(*input), false);
  CHECK(balanced && balanced->depth == expected_depth);
  auto output = engine.download();
  CHECK_OK(output);
  if (!output) return;
  CHECK_OK(check_canonical(*output));
  for (unsigned round = 0; round < 8; ++round) {
    std::vector<std::uint64_t> patterns(graph.num_pis);
    for (auto& word : patterns) {
      // Mostly zeros, so that the wide ANDs of complemented pairs are not always false.
      word = 0;
      for (unsigned bit = 0; bit < round; ++bit) word |= std::uint64_t{1} << random(64);
    }
    CHECK(test::simulate(*input, patterns) == test::simulate(*output, patterns));
  }
}

// A term finds the only partner it can share an AND with among more terms than a warp has
// lanes. The tree depends on that AND, so it is rebuilt before the tree looks for it.
void shared_pair_in_a_warp_tree() {
  gpu::RewriteEngine engine;
  constexpr unsigned kLeaves = 60;
  Aig graph = Aig::with_inputs(kLeaves + 1);
  const auto shared = graph.add_and(graph.pi_lit(2), graph.pi_lit(55));
  const auto late = lit_not(graph.add_and(shared, graph.pi_lit(kLeaves)));
  Lit tree = late;
  for (unsigned i = 0; i < kLeaves; ++i) tree = graph.add_and(tree, graph.pi_lit(i));
  graph.add_po(tree);
  graph.add_po(shared);
  const auto input = canonicalize(graph);
  CHECK_OK(input);
  if (!input) return;
  const auto balanced = engine.balance(&*input, depth(*input), false);
  // The shared AND, the late leaf, and one AND less than the 61 terms, one of them shared.
  CHECK(balanced && balanced->ands == 2 + kLeaves - 1);
  const auto output = engine.download();
  CHECK_OK(output);
  if (!output) return;
  std::vector<std::uint64_t> patterns(graph.num_pis, ~std::uint64_t{0});
  for (unsigned i = 0; i < graph.num_pis; ++i) patterns[i] ^= std::uint64_t{1} << i;
  CHECK(test::simulate(*input, patterns) == test::simulate(*output, patterns));
}

void balance_without_ands() {
  gpu::RewriteEngine engine;
  Aig graph = Aig::with_inputs(2);
  graph.add_po(lit_not(graph.pi_lit(1)));
  graph.add_po(graph.pi_lit(0));
  const auto balanced = engine.balance(&graph, 0, false);
  CHECK(balanced && balanced->ands == 0 && balanced->depth == 0);
  const auto output = engine.download();
  CHECK(output && *output == graph);
}

// Two levels over the inputs. More nodes than one upload range of balance.
Aig two_wide_levels() {
  constexpr unsigned kInputs = 2000, kSpan = 400;
  Aig graph = Aig::with_inputs(kInputs);
  std::vector<Lit> products;
  for (unsigned i = 0; i < kInputs; ++i)
    for (unsigned j = i + 1; j < kInputs && j <= i + kSpan; ++j)
      products.push_back(graph.add_and(graph.pi_lit(i), graph.pi_lit(j)));
  for (std::size_t i = 0; i + 1 < products.size(); ++i)
    graph.add_po(graph.add_and(products[i], lit_not(products[i + 1])));
  return graph;
}

// Each pass checks the order of an uploaded graph and measures its depth on the device.
// The errors are those of the host checks, and a rejected graph leaves the published
// snapshot and the device memory as they were.
void rejected_inputs() {
  Aig small = Aig::with_inputs(5);
  {
    const auto a = small.pi_lit(0), b = small.pi_lit(1), c = small.pi_lit(2);
    const auto delayed = small.add_and(small.add_and(a, b), c);
    small.add_po(small.add_and(delayed, small.pi_lit(3)));
    small.add_po(small.add_and(delayed, small.add_and(small.pi_lit(3), small.pi_lit(4))));
  }
  const auto valid = canonicalize(small);
  CHECK_OK(valid);
  if (!valid) return;
  const auto bound = depth(*valid);

  const Aig wide = two_wide_levels();
  CHECK(wide.num_nodes() > (1u << 20) && depth(wide) == 2);
  std::vector<Aig> unordered;
  unordered.reserve(9);  // the references below stay valid
  const auto broken = [&](const Aig& from) -> Aig& { return unordered.emplace_back(from); };
  {
    auto& self = broken(wide);  // the last AND names itself
    self.fanin0.back() = make_lit(self.num_nodes() - 1);
    auto& forward = broken(wide);  // two ANDs name a later node; the lower one is reported
    forward.fanin1[forward.first_and() + 7] = make_lit(forward.num_nodes() - 1);
    forward.fanin0[forward.num_nodes() - 3] = make_lit(forward.num_nodes() - 2);
    auto& input = broken(wide);
    input.fanin1[wide.num_pis] = small.pi_lit(0);
    auto& output = broken(wide);
    output.pos.back() = make_lit(output.num_nodes() + 5);
    auto& all = broken(wide);  // reported in the order of the host check
    all.pos[3] = make_lit(all.num_nodes());
    all.fanin0[all.num_nodes() - 2] = make_lit(all.num_nodes() + 9);
    all.fanin0[2] = small.pi_lit(0);
    auto& outside = broken(*valid);
    outside.fanin1.back() = kLitInvalid;
    auto& short_array = broken(*valid);
    short_array.fanin1.pop_back();
    auto& no_ands = broken(Aig::with_inputs(3));
    no_ands.add_po(no_ands.pi_lit(1));
    no_ands.add_po(make_lit(4));
    auto& no_ands_input = broken(Aig::with_inputs(3));
    no_ands_input.add_po(no_ands_input.pi_lit(1));
    no_ands_input.fanin0[3] = no_ands_input.pi_lit(0);
  }

  using Pass = Result<gpu::Snapshot> (*)(gpu::RewriteEngine&, const Aig*, std::uint32_t);
  const std::array<Pass, 4> passes{
      [](gpu::RewriteEngine& e, const Aig* g, std::uint32_t d) { return e.rewrite(g, d, 1, false); },
      [](gpu::RewriteEngine& e, const Aig* g, std::uint32_t d) { return e.balance(g, d, false); },
      [](gpu::RewriteEngine& e, const Aig* g, std::uint32_t d) { return e.refactor(g, d, 10, false); },
      [](gpu::RewriteEngine& e, const Aig* g, std::uint32_t d) {
        return e.resub(g, d, ResubSearchOptions{});
      }};
  const auto too_deep = [](const Result<gpu::Snapshot>& result) {
    return !result && result.error().code == ErrorCode::kInvalidGraph &&
           result.error().message == "max depth is below the current depth";
  };
  for (const auto pass : passes) {
    gpu::RewriteEngine engine;
    // Nothing is published yet.
    CHECK(too_deep(pass(engine, &*valid, bound - 1)));
    CHECK_ERR(engine.download(), ErrorCode::kInvalidGraph);
    const auto published = pass(engine, &*valid, bound);
    CHECK(published && published->depth <= bound);
    const auto snapshot = engine.download();
    CHECK_OK(snapshot);
    if (!published || !snapshot) continue;
    CHECK(depth(*snapshot) == published->depth);

    const auto held = engine.device_bytes();
    CHECK(too_deep(pass(engine, &wide, 1)));
    CHECK(too_deep(pass(engine, &*valid, bound - 1)));
    for (const auto& graph : unordered) {
      const auto expected = check_topological(graph);
      const auto result = pass(engine, &graph, 1u << 20);
      CHECK(!expected && !result && result.error().code == expected.error().code &&
            result.error().message == expected.error().message);
    }
    CHECK(engine.device_bytes() <= held);
    const auto kept = engine.download();
    CHECK(kept && *kept == *snapshot);
    const auto continued = pass(engine, nullptr, published->depth);
    CHECK(continued && continued->depth <= published->depth);
    CHECK(too_deep(pass(engine, nullptr, continued ? continued->depth - 1 : 0)));
    // An accepted graph of several upload ranges reports the depth the host computes.
    const auto large = pass(engine, &wide, 2);
    CHECK(large && large->depth <= 2);
  }
}

void resident_balance_tight_bound() {
  gpu::RewriteEngine engine;
  Aig graph = Aig::with_inputs(5);
  const auto a = graph.pi_lit(0), b = graph.pi_lit(1), c = graph.pi_lit(2);
  const auto d = graph.pi_lit(3), e = graph.pi_lit(4);
  const auto delayed = graph.add_and(graph.add_and(a, b), c);
  graph.add_po(graph.add_and(delayed, d));
  graph.add_po(graph.add_and(delayed, graph.add_and(d, e)));
  const auto input = canonicalize(graph);
  CHECK_OK(input);
  if (!input) return;
  const auto bound = depth(*input);
  const auto balanced = engine.balance(&*input, bound, true);
  CHECK(balanced && balanced->depth <= bound);
  const auto output = engine.download();
  CHECK(output && check_canonical(*output));
  CHECK(output && test::truth_tables(*output) == test::truth_tables(*input));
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

void small_graph_device() {
  gpu::RewriteEngine engine;
  Aig graph = Aig::with_inputs(2);
  graph.add_po(graph.add_and(graph.pi_lit(0), graph.pi_lit(1)));
  gpu::RoundStats stats;
  CHECK_OK(check_round(engine, graph, 1, &stats));
  CHECK(stats.device_bytes != 0 && stats.upload_ns != 0);
}

void narrow_graph_rewrite() {
  Aig graph = Aig::with_inputs(4);
  for (std::uint32_t chain = 0; chain < 2; ++chain) {
    Lit tail = graph.pi_lit(chain);
    for (std::uint32_t i = 0; i < 540; ++i)
      tail = lit_not(graph.add_and(tail, graph.pi_lit(2 + i % 2)));
    graph.add_po(tail);
  }
  auto input = canonicalize(graph);
  CHECK(input && input->num_ands() == 1080);
  if (!input) return;
  const auto bound = depth(*input);

  gpu::RewriteEngine automatic;
  gpu::RoundStats stats;
  CHECK_OK(check_round(automatic, *input, bound, nullptr, true));
  CHECK_OK(check_round(automatic, *input, bound, &stats));
  CHECK(stats.device_bytes > 0);
  const auto summary = automatic.rewrite(nullptr, bound, 0, true);
  CHECK(summary && summary->ands <= input->num_ands() && summary->depth <= bound);
  const auto rewritten = automatic.download();
  CHECK(rewritten && test::truth_tables(*rewritten) == test::truth_tables(*input));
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
  if (!canonical) return;
  const auto bound = depth(*canonical);
  CHECK(bound >= 1024);
  (void)check_round(engine, *canonical, bound);
  // Very narrow graphs use top-down cuts in both gain modes.
  (void)check_round(engine, *canonical, bound, nullptr, true);
}

void rewrite_medium_depth(gpu::RewriteEngine& engine, unsigned chain_length,
                           unsigned rounds, bool zero_gain) {
  Aig graph = Aig::with_inputs(8);
  for (unsigned i = 0; i < graph.num_pis; ++i) {
    for (unsigned j = i + 1; j < graph.num_pis; ++j) {
      Lit root = graph.add_and(graph.pi_lit(i), graph.pi_lit(j));
      for (unsigned level = 0; level < chain_length; ++level) {
        root = graph.add_and(lit_not(root), graph.pi_lit(level % graph.num_pis));
      }
      graph.add_po(root);
    }
  }

  auto original = canonicalize(graph);
  CHECK_OK(original);
  if (!original) return;
  const auto bound = depth(*original);
  CHECK(original->num_ands() == graph.num_ands() && bound == chain_length + 1);
  auto result = engine.rewrite(&*original, bound, rounds, zero_gain);
  CHECK_OK(result);
  if (!result) return;
  CHECK(result->ands < original->num_ands() && result->depth <= bound);
  auto rewritten = engine.download();
  CHECK_OK(rewritten);
  if (!rewritten) return;
  CHECK_OK(check_canonical(*rewritten));
  CHECK(test::truth_tables(*rewritten) == test::truth_tables(*original));
}

void deep_chain_avoids_depth_retry(gpu::RewriteEngine& engine) {
  Aig graph = Aig::with_inputs(5);
  Lit a = graph.pi_lit(0);
  const Lit b = graph.pi_lit(1), d = graph.pi_lit(3), e = graph.pi_lit(4);
  Lit carry = graph.add_and(graph.add_and(graph.pi_lit(2), d), e);
  constexpr unsigned kStages = 1100;
  for (unsigned stage = 0; stage < kStages; ++stage) {
    const Lit root = graph.add_and(graph.add_and(a, b), carry);
    // This product is at the root level and would be free without the restriction.
    graph.add_po(graph.add_and(b, carry));
    a = lit_not(graph.add_and(a, stage % 2 ? e : d));
    carry = lit_not(root);
  }
  graph.add_po(carry);
  auto original = canonicalize(graph);
  CHECK_OK(original);
  if (!original) return;

  gpu::RoundStats stats;
  auto rewritten = check_round(engine, *original, depth(*original) + 30, &stats);
  // Other candidates should still shrink the chain without a depth retry.
  constexpr auto kMinRetainedGain = 9 * kStages / 10;
  CHECK(rewritten && rewritten->num_ands() <= original->num_ands() - kMinRetainedGain);
  CHECK(stats.commit.committed > 0);
  CHECK(stats.commit.depth_retries == 0);
}

void deep_xor_reuses_existing_product(gpu::RewriteEngine& engine) {
  Aig graph = Aig::with_inputs(4);
  const Lit a = graph.pi_lit(0), b = graph.pi_lit(1);
  const Lit ab = graph.add_and(a, b);
  const Lit p = graph.add_and(a, lit_not(b)), q = graph.add_and(lit_not(a), b);
  graph.add_po(lit_not(graph.add_and(lit_not(p), lit_not(q))));
  graph.add_po(ab);
  Lit tail = graph.pi_lit(2);
  for (std::uint32_t i = 0; i < 1030; ++i) {
    tail = lit_not(graph.add_and(tail, graph.pi_lit(2 + i % 2)));
  }
  graph.add_po(tail);
  const auto original = canonicalize(graph);
  CHECK_OK(original);
  if (!original) return;
  const auto result = check_round(engine, *original, depth(*original));
  if (!result) return;
  const auto root = lit_id(result->pos[0]);
  CHECK(lit_id(result->fanin0[root]) == lit_id(result->pos[1]) ||
        lit_id(result->fanin1[root]) == lit_id(result->pos[1]));
}

void rewrite_cut_schedule() {
  using gpu::detail::use_layered_cuts;
  constexpr std::uint32_t fill = 512;
  const auto repeat = [](std::uint32_t width, unsigned count) {
    return std::vector<std::uint32_t>(count, width);
  };
  const auto from_widths = [](const std::vector<std::uint32_t>& widths) {
    std::vector<std::uint32_t> offsets{0};
    for (const auto width : widths) offsets.push_back(offsets.back() + width);
    return offsets;
  };
  // Levels that fill the device keep the dependent cuts, however many there are.
  CHECK(use_layered_cuts(from_widths(repeat(fill, 5000)), false, fill));
  CHECK(use_layered_cuts(from_widths(repeat(fill, 5000)), true, fill));
  // Less work per launch than the device holds spends the launch on dispatch.
  CHECK(!use_layered_cuts(from_widths(repeat(fill / 2, 40)), false, fill));
  CHECK(!use_layered_cuts(from_widths(repeat(fill / 2, 40)), true, fill));
  // A long run of one-node levels pads the work by far more than a quarter without zero gain.
  // With enough work behind it, zero gain still keeps the dependent cuts.
  auto widths = repeat(1, 1000);
  widths.push_back(2000 * fill);
  CHECK(!use_layered_cuts(from_widths(widths), false, fill));
  CHECK(use_layered_cuts(from_widths(widths), true, fill));
  // One fused run of one-node levels is one launch; padding still rejects it without zero gain.
  CHECK(!use_layered_cuts(from_widths(repeat(1, 1030)), false, fill));
  // A few narrow levels among wide ones add little padding.
  widths = repeat(8 * fill, 100);
  widths.insert(widths.begin() + 50, 3, 1);
  CHECK(use_layered_cuts(from_widths(widths), false, fill));
  // The same profile fills a smaller device but not a larger one.
  CHECK(use_layered_cuts(from_widths(repeat(100, 50)), false, 64));
  CHECK(!use_layered_cuts(from_widths(repeat(100, 50)), false, 256));
  CHECK(use_layered_cuts(from_widths({}), false, fill));
}

void zero_gain_ties_share_a_product(gpu::RewriteEngine& engine) {
  constexpr std::uint32_t kScheduledAnds = 1024;
  Aig graph = Aig::with_inputs(50);
  const auto a = graph.pi_lit(0), b = graph.pi_lit(1);
  const auto c = graph.pi_lit(2), d = graph.pi_lit(3);
  graph.add_po(graph.add_and(graph.add_and(a, c), d));
  graph.add_po(graph.add_and(graph.add_and(b, c), d));
  // Give both layers enough work to use bottom-up cuts.
  for (unsigned i = 4; i < graph.num_pis && graph.num_ands() < kScheduledAnds; ++i) {
    for (unsigned j = i + 1; j < graph.num_pis && graph.num_ands() < kScheduledAnds; ++j) {
      graph.add_po(graph.add_and(graph.pi_lit(i), graph.pi_lit(j)));
    }
  }

  auto original = canonicalize(graph);
  CHECK_OK(original);
  if (!original) return;
  CHECK(original->num_ands() == kScheduledAnds);
  auto rewritten = engine.round(*original, 2, nullptr, true);
  CHECK_OK(rewritten);
  if (!rewritten) return;

  // Both zero-gain alternatives build c & d, which strash can share.
  CHECK(rewritten->num_ands() + 1 == original->num_ands());
  CHECK(depth(*rewritten) == 2);
  CHECK_OK(check_canonical(*rewritten));
  std::mt19937_64 rng(26);
  std::vector<std::uint64_t> patterns(graph.num_pis);
  for (auto& pi : patterns) pi = rng();
  CHECK(test::simulate(*rewritten, patterns) == test::simulate(*original, patterns));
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

void fold_mux_cascades(gpu::RewriteEngine& engine) {
  Aig g = Aig::with_inputs(8);
  const auto mux = [&](Lit select, Lit take, Lit hold) {
    const auto on = g.add_and(select, take);
    const auto off = g.add_and(lit_not(select), hold);
    return lit_not(g.add_and(lit_not(on), lit_not(off)));
  };
  const auto cascade = [&](const std::array<Lit, 4>& selects, Lit take, Lit hold) {
    for (const auto select : selects) take = mux(select, take, hold);
    return take;
  };
  const Lit a = g.pi_lit(0), b = lit_not(g.pi_lit(1)), c = g.pi_lit(2), d = g.pi_lit(3);
  // Both selectors contain the same three literals, in different cascade orders.
  const Lit left = cascade({a, c, d, b}, g.pi_lit(4), g.pi_lit(5));
  const Lit right = cascade({lit_not(d), b, a, c}, lit_not(g.pi_lit(6)), g.pi_lit(7));
  g.pos = {left, lit_not(right)};
  const auto original = canonicalize(g);
  CHECK_OK(original);
  if (!original) return;
  CHECK(original->num_ands() == 24);
  const auto rewritten = check_round(engine, *original, depth(*original));
  // Two four-literal selectors share two ANDs and each drives a three-AND mux.
  CHECK(rewritten && rewritten->num_ands() == 10 && depth(*rewritten) == 5);
}

void factor_shared_disjunction(gpu::RewriteEngine& engine) {
  auto original = canonicalize(test::disjunction_with_shared_factors());
  CHECK_OK(original);
  if (!original) return;
  gpu::RoundStats stats;
  auto rewritten = check_round(engine, *original, depth(*original), &stats, true);
  CHECK(rewritten && rewritten->num_ands() == 9);
  CHECK(stats.device_bytes > 0 && stats.commit.gain_sum == 2);
}

}  // namespace

// Each stage is an XOR with a product that the stage below makes redundant, so a batch
// leaves work that only shows once it is committed. The pass repeats on what it changed.
void followup_rounds(gpu::RewriteEngine& engine) {
  Aig graph = Aig::with_inputs(3);
  const Lit d = graph.pi_lit(1), e = graph.pi_lit(2);
  Lit carry = graph.pi_lit(0);
  for (unsigned stage = 0; stage < 300; ++stage) {
    const Lit in = stage % 2 ? e : d;
    const Lit p = graph.add_and(carry, lit_not(in)), q = graph.add_and(lit_not(carry), in);
    const Lit x = lit_not(graph.add_and(lit_not(p), lit_not(q)));
    carry = lit_not(graph.add_and(x, lit_not(graph.add_and(carry, graph.add_and(in, carry)))));
  }
  graph.add_po(carry);
  auto original = canonicalize(graph);
  CHECK_OK(original);
  if (!original) return;
  gpu::RoundStats stats;
  auto rewritten = check_round(engine, *original, depth(*original), &stats);
  CHECK(rewritten && rewritten->num_ands() * 10 <= original->num_ands());
  CHECK(stats.followup_rounds >= 2 && stats.followup_committed >= stats.followup_rounds);
  CHECK(stats.followup_removed > 0);
  // Without a spare node slot the rounds continue on a renumbered graph.
  engine.limit_followup_slots(0);
  gpu::RoundStats tight;
  auto renumbered = check_round(engine, *original, depth(*original), &tight);
  engine.limit_followup_slots(~0u);
  CHECK(tight.followup_restarts == 1 && tight.followup_rounds >= 2);
  CHECK(renumbered && renumbered->num_ands() * 10 <= original->num_ands());
  // The -z variant follows its batch with positive-gain rounds as well.
  gpu::RoundStats zero;
  auto zeroed = check_round(engine, *original, depth(*original), &zero, true);
  CHECK(zero.followup_rounds >= 1);
  CHECK(zeroed && zeroed->num_ands() * 10 <= original->num_ands());
}

int main() {
  expanded_library_truths();
  gpu::RewriteEngine engine;
  small_graph_device();
  narrow_graph_rewrite();
  resident_snapshot();
  // Exercise the last local insertion sort and the first global radix sort.
  resident_balance(64, 7);
  resident_balance(65, 8);
  wide_balance_tree();
  wide_tree_after_sharing_retry();
  mixed_balance_trees();
  shared_pair_in_a_warp_tree();
  balance_without_ands();
  resident_balance_tight_bound();
  rejected_inputs();
  device_commit_policy();
  noncanonical_input(engine);
  small_cuts(engine);
  overlapping_owners(engine);
  reuse_later_node(engine);
  depth_limit(engine);
  zero_gain(engine);
  rewrite_cut_schedule();
  zero_gain_ties_share_a_product(engine);
  factor_shared_disjunction(engine);
  fold_mux_cascades(engine);
  rewrite_medium_depth(engine, 340, 0, true);
  rewrite_medium_depth(engine, 300, 0, true);
  rewrite_medium_depth(engine, 190, 1, false);
  deep_narrow(engine);
  deep_chain_avoids_depth_retry(engine);
  followup_rounds(engine);
  deep_xor_reuses_existing_product(engine);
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
