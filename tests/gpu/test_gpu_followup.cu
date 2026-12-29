// The follow-up rounds: which roots a round lists, and the in-place commit.
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>
#include <cuda_runtime.h>

#include "followup.cuh"
#include "gpu/analysis.hpp"
#include "resub/search_core.hpp"
#include "root_order.cuh"
#include "test_util.hpp"

namespace {

using namespace aig;
using namespace aig::gpu::detail;

constexpr std::uint32_t kUnchanged = kInfoSame | (kInfoFanoutSame << kInfoFanoutShift);

// One graph on the device with spare node slots, ready for rounds.
struct Rounds {
  gpu::DeviceAig source;
  gpu::DeviceAnalysis analysis;
  WordBuffer hash_words, arrays, info_words, record_words;
  HashView hash;
  Followup rounds;
  std::uint32_t capacity = 0;

  bool begin(const Aig& graph, std::span<const std::uint32_t> info,
             WordBuffer* deferred_index = nullptr) {
    const auto nodes = graph.num_nodes();
    capacity = nodes + graph.num_ands();
    if (!gpu::upload_resident(graph, source) || !gpu::analyze_resident(source, analysis) ||
        !prepare_hash(source.view(), hash_words, hash, nullptr, false) ||
        !arrays.reserve(2 * std::size_t{capacity} + graph.num_pos()) ||
        !info_words.reserve(nodes) || info.size() != nodes)
      return false;
    auto* first = arrays.data();
    auto* second = first + capacity;
    auto* pos = second + capacity;
    const auto copy = [](std::uint32_t* to, const std::uint32_t* from, std::size_t count) {
      return !count ||
             cudaMemcpy(to, from, count * sizeof(*to), cudaMemcpyHostToDevice) == cudaSuccess;
    };
    if (!copy(first, graph.fanin0.data(), nodes) || !copy(second, graph.fanin1.data(), nodes) ||
        !copy(pos, graph.pos.data(), graph.num_pos()) ||
        !copy(info_words.data(), info.data(), nodes))
      return false;
    const gpu::AigView view{first, second, pos, nodes, graph.first_and(), graph.num_pos()};
    return rounds.begin(first, second, pos, view, capacity, analysis.view(), info_words.data(),
                        hash, deferred_index).has_value();
  }

  std::vector<NodeId> listed() {
    // A round may first stop for a rebuilt hash, as in the pass.
    do {
      if (rounds.hash_full()) CHECK(rounds.make_room(nullptr).has_value());
      CHECK(rounds.resume(nullptr).has_value());
      CHECK(rounds.enqueue_frontier(~0u, nullptr).has_value());
      CHECK(rounds.sync(nullptr).has_value());
    } while (rounds.stopped() & kStopHost);
    const auto active = rounds.active();
    std::vector<NodeId> roots(active);
    if (!roots.empty()) {
      CHECK(cudaMemcpy(roots.data(), rounds.input().roots, roots.size() * sizeof(NodeId),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    }
    std::ranges::sort(roots);
    return roots;
  }

  // Commits the records as one round's winners. Their own ANDs start at `local_base`.
  bool commit(std::span<const gpu::ReplacementRecord> records, NodeId local_base, bool& shrank) {
    if (!record_words.reserve(records.size_bytes() / sizeof(std::uint32_t) + 1)) return false;
    auto* winners = record_words.data();
    auto* device = reinterpret_cast<gpu::ReplacementRecord*>(winners + 1);
    const auto count = static_cast<std::uint32_t>(records.size());
    if (cudaMemcpy(device, records.data(), records.size_bytes(), cudaMemcpyHostToDevice) !=
            cudaSuccess ||
        cudaMemcpy(winners, &count, sizeof(count), cudaMemcpyHostToDevice) != cudaSuccess)
      return false;
    // An empty frontier ends the rounds; these winners come from the test instead.
    // One sweep wave, so the host finishes the merges the commit leaves.
    if (!rounds.resume(nullptr) || !rounds.enqueue_carry_found(nullptr) ||
        !rounds.enqueue_commit(device, winners, local_base, 1, nullptr) || !rounds.sync(nullptr))
      return false;
    if (rounds.sweeping() && !rounds.finish_commit(nullptr)) return false;
    if (rounds.stopped() & (kStopRestart | kStopBroken)) return false;
    shrank = !(rounds.stopped() & kStopDone);
    return true;
  }
};

Aig download(gpu::AigView view, std::uint32_t pis) {
  Aig graph;
  graph.num_pis = pis;
  graph.fanin0.resize(view.node_count);
  graph.fanin1.resize(view.node_count);
  graph.pos.resize(view.po_count);
  const auto copy = [](std::vector<Lit>& to, const Lit* from) {
    return to.empty() ||
           cudaMemcpy(to.data(), from, to.size() * sizeof(Lit), cudaMemcpyDeviceToHost) == cudaSuccess;
  };
  CHECK(copy(graph.fanin0, view.fanin0) && copy(graph.fanin1, view.fanin1) &&
        copy(graph.pos, view.pos));
  return graph;
}

// The reverse walk waits only for AND users, even at nodes that also drive POs.
Aig finish_and_check(Followup& rounds, const Aig& graph, WordBuffer* carried) {
  WordBuffer scratch, output;
  gpu::AigView view;
  const std::uint32_t *and_uses = nullptr, *and_key = nullptr;
  CHECK(rounds.finish(scratch, output, view, carried, and_uses, and_key).has_value());
  const auto compact = download(view, graph.num_pis);
  CHECK_OK(check_topological(compact));
  CHECK(test::truth_tables(compact) == test::truth_tables(graph));
  std::vector<std::uint32_t> expected(view.node_count), actual(view.node_count);
  for (NodeId id = compact.first_and(); id < compact.num_nodes(); ++id) {
    ++expected[lit_id(compact.fanin0[id])];
    ++expected[lit_id(compact.fanin1[id])];
  }
  CHECK(cudaMemcpy(actual.data(), and_uses, actual.size() * sizeof(std::uint32_t),
                   cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(actual == expected);
  // Every AND of one key can be analyzed at once.
  std::vector<std::uint32_t> key(view.node_count);
  if (const auto ands = view.node_count - view.first_and)
    CHECK(cudaMemcpy(key.data() + view.first_and, and_key, ands * sizeof(std::uint32_t),
                     cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(std::ranges::is_sorted(key));
  for (NodeId id = compact.first_and(); id < compact.num_nodes(); ++id)
    CHECK(key[lit_id(compact.fanin0[id])] < key[id] && key[lit_id(compact.fanin1[id])] < key[id]);
  return compact;
}

// A chain of eight ANDs. The third has four users, the others one.
struct Chain {
  Aig graph = Aig::with_inputs(4);
  std::vector<NodeId> node;
  Chain() {
    Lit tail = graph.add_and(graph.pi_lit(0), graph.pi_lit(1));
    node.push_back(lit_id(tail));
    for (unsigned i = 1; i < 8; ++i) {
      tail = graph.add_and(lit_not(tail), graph.pi_lit(i % 2 ? 2 : 3));
      node.push_back(lit_id(tail));
    }
    graph.add_po(tail);
    for (unsigned i = 0; i < 3; ++i) graph.add_po(make_lit(node[2]));
  }
  std::vector<NodeId> nodes(unsigned first, unsigned last) const {
    return {node.begin() + first, node.begin() + last + 1};
  }
};

void listed_roots() {
  const Chain chain;
  const auto nodes = chain.graph.num_nodes();
  const auto a = lit_id(chain.graph.pi_lit(0)), b = lit_id(chain.graph.pi_lit(1));
  const auto list = [&](NodeId at, std::uint32_t word) {
    std::vector<std::uint32_t> info(nodes, kUnchanged);
    if (at) info[at] = word;
    Rounds r;
    CHECK(r.begin(chain.graph, info));
    return r.listed();
  };
  // Nothing changed and no root has a candidate left.
  CHECK(list(0, 0).empty());
  // Carry: a root whose candidate lost in the last selection is evaluated again, even
  // with nothing changed around it.
  CHECK(list(chain.node[3], kUnchanged | kInfoCarry) == chain.nodes(3, 3));
  // Cone: a new node and the roots up to four fanout hops above it. Its fanin has a new
  // user and a fanout of one, so that node is listed too.
  CHECK(list(chain.node[1], 0) == chain.nodes(0, 5));
  // The node that took over the users of a replaced root counts as changed.
  CHECK(list(b, kUnchanged | kInfoTarget) == chain.nodes(0, 3));
  // Fanout: a count that was 2 and is 1 changes what the roots above can remove.
  CHECK(list(chain.node[1], kInfoSame | (2u << kInfoFanoutShift)) == chain.nodes(1, 5));
  // A count that stays above every value an evaluation compares it with does not, and
  // neither does the count of an input, which no root removes.
  CHECK(list(chain.node[2], kInfoSame | (5u << kInfoFanoutShift)).empty());
  CHECK(list(a, kInfoSame | (2u << kInfoFanoutShift)).empty());
}

void check_output(Rounds& rounds, const Aig& graph, std::uint32_t ands) {
  const auto compact = finish_and_check(rounds.rounds, graph, nullptr);
  CHECK(compact.num_ands() == ands);
}

// One sweep can move both an inverted PO and an AND without an index.
void single_sweep() {
  auto graph = Aig::with_inputs(3);
  const Lit a = graph.pi_lit(0), b = graph.pi_lit(1), c = graph.pi_lit(2);
  const Lit x = graph.add_and(a, b), redundant = graph.add_and(a, x);
  graph.add_po(lit_not(redundant));
  const Lit user = graph.add_and(c, redundant);
  graph.add_po(user);
  WordBuffer index;
  Rounds rounds;
  std::vector<std::uint32_t> info(graph.num_nodes(), kUnchanged);
  info[lit_id(redundant)] |= kInfoCarry;
  CHECK(rounds.begin(graph, info, &index));
  CHECK(rounds.listed() == std::vector<NodeId>{lit_id(redundant)});
  CHECK(index.bytes() == 0);
  const gpu::ReplacementRecord records[] = {{{lit_id(redundant), 1, 1, 0, 0}, x, 0, {}}};
  bool shrank = false;
  CHECK(rounds.commit(records, graph.num_nodes(), shrank));
  CHECK(shrank && index.bytes() == 0);
  // A second listing without an index must still find the changed cone.
  const std::vector<NodeId> expected{lit_id(x), lit_id(user)};
  CHECK(rounds.listed() == expected);
  CHECK(index.bytes() == 0);
  check_output(rounds, graph, 2);
}

// Removing a redundant root merges its user, then the next user. The
// second sweep must also find the newly appended AND that reads left.
void merged_users(bool deferred) {
  auto graph = Aig::with_inputs(5);
  const Lit a = graph.pi_lit(0), b = graph.pi_lit(1), c = graph.pi_lit(2), d = graph.pi_lit(3);
  const Lit e = graph.pi_lit(4);
  const Lit x = graph.add_and(a, b), redundant = graph.add_and(a, x);
  const Lit left = graph.add_and(c, redundant), right = graph.add_and(c, x);
  graph.add_po(graph.add_and(d, left));
  graph.add_po(graph.add_and(d, right));
  const Lit side = graph.add_and(graph.add_and(c, left), e);
  graph.add_po(side);
  WordBuffer index;
  Rounds rounds;
  const std::vector<std::uint32_t> info(graph.num_nodes(), kUnchanged);
  CHECK(rounds.begin(graph, info, deferred ? &index : nullptr));
  CHECK(rounds.listed().empty());
  CHECK(index.bytes() == 0);
  const Lit local = make_lit(graph.num_nodes());
  const gpu::ReplacementRecord records[] = {
      {{lit_id(redundant), 1, 1, 0, 0}, x, 0, {}},
      {{lit_id(side), 1, 2, 0, 0}, local, 1, {left, e}},
  };
  bool shrank = false;
  CHECK(rounds.commit(records, graph.num_nodes(), shrank));
  CHECK((index.bytes() != 0) == deferred);
  CHECK(rounds.rounds.counts().created == 1);
  CHECK(shrank && rounds.rounds.ands() == 4);
  check_output(rounds, graph, 4);
}

// The second hop must include the narrow branch even when its sibling
// switches the whole frontier to a scan of the live ANDs.
void wide_frontier() {
  constexpr unsigned width = 257;
  auto graph = Aig::with_inputs(width + 8);
  const auto pi = [&](unsigned i) { return graph.pi_lit(i); };
  const Lit x = graph.add_and(pi(0), pi(1)), redundant = graph.add_and(x, pi(0));
  const Lit seed = graph.add_and(redundant, pi(2));
  const Lit wide = graph.add_and(seed, pi(3)), narrow = graph.add_and(seed, pi(4));
  const Lit side = graph.add_and(pi(5), narrow);
  Lit last = 0;
  for (unsigned i = 0; i < width; ++i) {
    last = graph.add_and(lit_not(wide), pi(i + 8));
    graph.add_po(last);
  }
  const Lit joined = graph.add_and(side, last);
  const Lit boundary = graph.add_and(joined, pi(6));
  graph.add_po(graph.add_and(boundary, pi(7)));  // hop five
  graph.add_po(graph.add_and(pi(6), pi(7)));     // unrelated

  // A carried root already has a list slot when the third hop reaches
  // it. It must still expand to the boundary, without being listed twice.
  Rounds rounds;
  std::vector<std::uint32_t> info(graph.num_nodes(), kUnchanged);
  info[lit_id(joined)] |= kInfoCarry;
  CHECK(rounds.begin(graph, info));
  CHECK(rounds.listed() == std::vector<NodeId>{lit_id(joined)});
  CHECK(cudaMemset(rounds.rounds.input().found + lit_id(joined), 1, 1) == cudaSuccess);
  const gpu::ReplacementRecord records[] = {{{lit_id(redundant), 1, 1, 0, 0}, x, 0, {}}};
  bool shrank = false;
  CHECK(rounds.commit(records, graph.num_nodes(), shrank));
  CHECK(shrank);
  // x changed users and seed changed fanins. The remaining reachable
  // roots through hop four occupy consecutive IDs, in construction order.
  std::vector<NodeId> expected{lit_id(x)};
  for (auto id = lit_id(seed); id <= lit_id(boundary); ++id) expected.push_back(id);
  CHECK(rounds.listed() == expected);
}

void commit_in_place(unsigned extra_pos) {
  auto graph = Aig::with_inputs(4);
  const Lit a = graph.pi_lit(0), b = graph.pi_lit(1), c = graph.pi_lit(2), d = graph.pi_lit(3);
  const Lit p = graph.add_and(a, b), q = graph.add_and(p, c);
  const Lit r = graph.add_and(q, a);  // equal to q
  const Lit s = graph.add_and(r, d), t = graph.add_and(lit_not(r), c);
  const Lit u = graph.add_and(d, b), v = graph.add_and(d, c);
  const Lit x = graph.add_and(u, lit_not(v));
  for (unsigned i = 0; i < extra_pos; ++i) graph.add_po(lit_not_cond(r, i % 2 != 0));
  for (const auto po : {s, t, x}) graph.add_po(po);
  const std::vector<std::uint32_t> info(graph.num_nodes(), kUnchanged);

  Rounds rounds;
  CHECK(rounds.begin(graph, info));
  CHECK(rounds.listed().empty());
  // One replacement names an existing node. The other adds an AND and reuses none.
  const Lit local = make_lit(graph.num_nodes());
  const gpu::ReplacementRecord records[] = {
      {{lit_id(r), 1, 2, 0, 0}, q, 0, {}},
      {{lit_id(x), 1, 2, 0, 0}, local + 2, 2, {b, lit_not(c), d, local}},
  };
  bool shrank = false;
  CHECK(rounds.commit(records, graph.num_nodes(), shrank));
  CHECK(shrank && rounds.rounds.edited() && rounds.rounds.ands() == 6);
  CHECK(rounds.rounds.counts().committed == 2);
  std::uint32_t broken = ~0u;
  CHECK(rounds.rounds.broken_edges(broken).has_value());
  CHECK(broken == 0);
  // The users of the replaced root and the new nodes are evaluated next.
  const auto next = rounds.listed();
  for (const auto root : {lit_id(s), lit_id(t), lit_id(local), lit_id(local + 2)})
    CHECK(std::ranges::binary_search(next, root));
  CHECK(!std::ranges::binary_search(next, lit_id(r)) && next.size() <= 6);
  const auto carry = std::ssize(next);

  // The carried roots survive the renumbering that makes room for more rounds.
  WordBuffer carried;
  const auto compact = finish_and_check(rounds.rounds, graph, &carried);
  CHECK(compact.num_ands() == 6);
  std::vector<std::uint32_t> words(compact.num_nodes());
  CHECK(cudaMemcpy(words.data(), carried.data(), words.size() * sizeof(std::uint32_t),
                   cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(std::ranges::count(words, kUnchanged | kInfoCarry) == carry);
  CHECK(std::ranges::count(words, kUnchanged) == std::ssize(words) - carry);
  Rounds again;
  CHECK(again.begin(compact, words));
  CHECK(std::ssize(again.listed()) == carry);
}

void remove_all_ands() {
  auto graph = Aig::with_inputs(2);
  const auto a = graph.pi_lit(0), b = graph.pi_lit(1);
  const auto inner = graph.add_and(lit_not(a), b);
  const auto root = graph.add_and(a, lit_not(inner));  // equal to a
  for (const auto po : {root, lit_not(root), a, kLitFalse, kLitTrue}) graph.add_po(po);
  const std::vector<std::uint32_t> info(graph.num_nodes(), kUnchanged);
  Rounds rounds;
  CHECK(rounds.begin(graph, info));
  CHECK(rounds.listed().empty());
  const gpu::ReplacementRecord records[] = {{{lit_id(root), 2, 0, 0, 0}, a, 0, {}}};
  bool shrank = false;
  CHECK(rounds.commit(records, graph.num_nodes(), shrank));
  CHECK(shrank && rounds.rounds.ands() == 0);
  const auto compact = finish_and_check(rounds.rounds, graph, nullptr);
  CHECK(compact.num_ands() == 0);
}

// All live roots have PI fanins and level one, so the only two scheduling
// keys here are unused and live. Each bin must break ties by input position.
void check_root_order() {
  constexpr unsigned count = kBinRoots + kBinThreads + 3;
  auto graph = Aig::with_inputs(count + 1);
  std::vector<NodeId> roots;
  for (unsigned i = 0; i < count; ++i) {
    const auto node = graph.add_and(graph.pi_lit(0), graph.pi_lit(i + 1));
    roots.push_back(lit_id(node));
    if (i % 3) graph.add_po(node);
  }
  Rounds rounds;
  CHECK(rounds.begin(graph, std::vector<std::uint32_t>(graph.num_nodes(), kUnchanged)));
  const auto input = rounds.rounds.input();
  const resub_detail::GraphView view{input.graph.fanin0, input.graph.fanin1,
                                    input.analysis.fanout, input.analysis.level,
                                    nullptr, nullptr, nullptr,
                                    input.graph.first_and, graph.num_nodes()};
  WordBuffer list, output;
  CHECK(list.reserve(count).has_value());
  CHECK(output.reserve(count).has_value());
  for (bool listed : {false, true}) {
    if (listed) std::ranges::reverse(roots);
    CHECK(cudaMemcpy(list.data(), roots.data(), count * sizeof(NodeId),
                     cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(group_roots(view, listed ? list.data() : nullptr, count, output.data(), nullptr));
    auto expected = roots;
    for (unsigned start = 0; start < count; start += kBinRoots)
      std::stable_partition(expected.begin() + start,
                            expected.begin() + std::min(start + kBinRoots, count),
                            [&](NodeId id) { return (id - graph.first_and()) % 3 == 0; });
    std::vector<NodeId> actual(count);
    CHECK(cudaMemcpy(actual.data(), output.data(), count * sizeof(NodeId),
                     cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(actual == expected);
  }
}

// Independent (a & b) | (a & !b) roots exercise a short list, partial
// warps and a replay when the follow-up candidate buffer overflows.
void search_list_sizes() {
  constexpr unsigned copies = 174763;  // 524,289 ANDs, a partial group for both searches.
  auto graph = Aig::with_inputs(copies + 1);
  const auto a = graph.pi_lit(0);
  std::vector<NodeId> roots;
  for (unsigned i = 1; i <= copies; ++i) {
    const auto b = graph.pi_lit(i);
    const auto lo = graph.add_and(a, b);
    const auto hi = graph.add_and(a, lit_not(b));
    const auto root = graph.add_and(lit_not(lo), lit_not(hi));
    graph.add_po(lit_not(root));
    roots.push_back(lit_id(root));
  }

  Rounds rounds;
  CHECK(rounds.begin(graph, std::vector<std::uint32_t>(graph.num_nodes(), kUnchanged)));
  WordBuffer list;
  CHECK(list.reserve(copies).has_value());
  CHECK(cudaMemcpy(list.data(), roots.data(), roots.size() * sizeof(NodeId),
                   cudaMemcpyHostToDevice) == cudaSuccess);
  gpu::CandidateEvaluator evaluator;
  const unsigned leaves = 10;
  gpu::FollowupInput input{rounds.source.view(), rounds.analysis.view(), nullptr,
                           1, nullptr, graph.num_nodes()};
  std::uint32_t candidates = 0, winners = 0;
  CHECK(!evaluator.run_followup(input, rounds.hash, 2, &leaves, candidates, winners));
  input.roots = list.data();
  for (unsigned n : {1u, 31u, 32u, 33u, 2049u, 4097u, 16385u, 131073u}) {
    input.count = n;
    CHECK(evaluator.run_followup(input, rounds.hash, 2, &leaves, candidates, winners).has_value());
    CHECK(candidates == n && winners == n);
  }

  // A fresh evaluator has to replay the grouped scan to store all winners.
  gpu::CandidateEvaluator resub;
  CHECK(resub.run_resub_device(rounds.source, rounds.analysis, 2, {.max_leaves = 12}).has_value());
  CHECK(cudaMemcpy(&winners, resub.selected_view().count, sizeof(winners),
                   cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(winners == copies);
  for (const unsigned k : {6u, 12u}) {
    const ResubSearchOptions options{.max_leaves = k, .max_new_nodes = 2};
    for (unsigned n : {1u, 31u, 32u, 33u, 2049u}) {
      input.count = n;
      CHECK(resub.run_followup(input, rounds.hash, 2, nullptr, candidates, winners,
                                &options).has_value());
      CHECK(candidates == n && winners == n);
    }
  }
}

// Constrain only the evaluator, without taking free memory from other GPU users.
// A full list needs 144 B of cuts plus 36 B of match storage per root.
void bounded_rewrite_list() {
  DeviceFill fill;
  CHECK(device_fill(fill).has_value());
  const auto batch = 4 * fill.resident_threads;
  if (!batch) return;
  // Leave room for pool allocation granularity and end on a one-root tail.
  const auto count = std::max(3u, 1u + (1u << 20) / batch) * batch + 1;
  // Give each filler root a distinct pair of inputs.
  constexpr unsigned row = 1024;
  auto graph = Aig::with_inputs(4 + row + (count + row - 1) / row);
  std::vector<NodeId> roots;
  roots.reserve(count);
  const auto add = [&](Lit lit) {
    graph.add_po(lit);
    roots.push_back(lit_id(lit));
  };
  // Only the first and last roots simplify: (a & b) | (a & !b).
  const auto reduce = [&](unsigned i) {
    const auto a = graph.pi_lit(i), b = graph.pi_lit(i + 1);
    const auto lo = graph.add_and(a, b);
    const auto hi = graph.add_and(a, lit_not(b));
    add(graph.add_and(lit_not(lo), lit_not(hi)));
  };
  reduce(0);
  for (unsigned i = 0; i < count - 2; ++i)
    add(graph.add_and(graph.pi_lit(4 + i % row), graph.pi_lit(4 + row + i / row)));
  reduce(2);

  gpu::DeviceAig source;
  gpu::DeviceAnalysis analysis;
  WordBuffer list, hash_words;
  HashView hash;
  CHECK(gpu::upload_resident(graph, source).has_value());
  CHECK(gpu::analyze_resident(source, analysis).has_value());
  CHECK(prepare_hash(source.view(), hash_words, hash, nullptr, false).has_value());
  CHECK(list.reserve(count).has_value());
  CHECK(cudaMemcpy(list.data(), roots.data(), count * sizeof(NodeId),
                   cudaMemcpyHostToDevice) == cudaSuccess);

  int device = 0;
  cudaMemPool_t saved{}, pool{};
  CHECK(cudaGetDevice(&device) == cudaSuccess);
  CHECK(cudaDeviceGetMemPool(&saved, device) == cudaSuccess);
  cudaMemPoolProps props{};
  props.allocType = cudaMemAllocationTypePinned;
  props.location = {cudaMemLocationTypeDevice, device};
  props.maxSize = std::size_t{160} * count;
  CHECK(cudaMemPoolCreate(&pool, &props) == cudaSuccess);
  if (!pool) return;
  CHECK(cudaDeviceSetMemPool(device, pool) == cudaSuccess);
  {
    gpu::CandidateEvaluator evaluator;
    const gpu::FollowupInput input{source.view(), analysis.view(), list.data(), count,
                                   nullptr, graph.num_nodes()};
    std::uint32_t candidates = 0, winners = 0;
    const auto status = evaluator.run_followup(input, hash, 2, nullptr, candidates, winners);
    CHECK(status.has_value());
    if (status) {
      CHECK(candidates == 2 && winners == 2);
      CHECK(evaluator.followup_capacity().roots == batch);
    } else {
      std::println(stderr, "rewrite follow-up: {}", status.error());
      cudaGetLastError();  // Do not pass an allocation failure on to the next test.
    }
  }
  CHECK(cudaDeviceSetMemPool(device, saved) == cudaSuccess);
  CHECK(cudaMemPoolDestroy(pool) == cudaSuccess);
}

// A released buffer stays in the pool for the next one until the pool is trimmed.
void pool_keeps_released_memory() {
  const auto reserved = [] {
    cudaMemPool_t pool{};
    unsigned long long bytes = 0;
    int device = 0;
    CHECK(cudaGetDevice(&device) == cudaSuccess);
    CHECK(cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess);
    CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &bytes) == cudaSuccess);
    return static_cast<std::size_t>(bytes);
  };
  constexpr std::size_t words = std::size_t{1} << 26;
  gpu::detail::WordBuffer buffer;
  CHECK(buffer.reserve(words).has_value());
  CHECK(buffer.discard().has_value());
  CHECK(cudaDeviceSynchronize() == cudaSuccess);
  const auto kept = reserved();
  CHECK(kept >= words * sizeof(std::uint32_t));
  CHECK(gpu::detail::trim_pool() == cudaSuccess);
  CHECK(reserved() + words * sizeof(std::uint32_t) <= kept);
}

}  // namespace

int main() {
  pool_keeps_released_memory();
  check_root_order();
  search_list_sizes();
  bounded_rewrite_list();
  listed_roots();
  single_sweep();
  merged_users(false);
  merged_users(true);
  wide_frontier();
  commit_in_place(0);
  // Two full warps and one lane of a partial warp reference r. Redirecting
  // these outputs also exhausts the link pool and rebuilds the index.
  commit_in_place(65);
  remove_all_ands();
  return test::finish("test_gpu_followup");
}
