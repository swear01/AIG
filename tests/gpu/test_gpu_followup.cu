// The follow-up rounds: which roots a round lists, and the in-place commit.
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>
#include <cuda_runtime.h>

#include "followup.cuh"
#include "gpu/analysis.hpp"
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

  bool begin(const Aig& graph, std::span<const std::uint32_t> info) {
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
                        hash).has_value();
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

// Removing a redundant root merges its user, then the next user. All
// three redirects must still seed removal after the host drains the waves.
void merged_users() {
  auto graph = Aig::with_inputs(4);
  const Lit a = graph.pi_lit(0), b = graph.pi_lit(1), c = graph.pi_lit(2), d = graph.pi_lit(3);
  const Lit x = graph.add_and(a, b), redundant = graph.add_and(a, x);
  const Lit left = graph.add_and(c, redundant), right = graph.add_and(c, x);
  graph.add_po(graph.add_and(d, left));
  graph.add_po(graph.add_and(d, right));
  Rounds rounds;
  const std::vector<std::uint32_t> info(graph.num_nodes(), kUnchanged);
  CHECK(rounds.begin(graph, info));
  CHECK(rounds.listed().empty());
  const gpu::ReplacementRecord records[] = {{{lit_id(redundant), 1, 1, 0, 0}, x, 0, {}}};
  bool shrank = false;
  CHECK(rounds.commit(records, graph.num_nodes(), shrank));
  CHECK(shrank && rounds.rounds.ands() == 3);
  WordBuffer scratch, output;
  gpu::AigView view;
  CHECK(rounds.rounds.finish(scratch, output, view, nullptr).has_value());
  const auto compact = download(view, graph.num_pis);
  CHECK_OK(check_topological(compact));
  CHECK(compact.num_ands() == 3);
  CHECK(test::truth_tables(compact) == test::truth_tables(graph));
}

void commit_in_place() {
  auto graph = Aig::with_inputs(4);
  const Lit a = graph.pi_lit(0), b = graph.pi_lit(1), c = graph.pi_lit(2), d = graph.pi_lit(3);
  const Lit p = graph.add_and(a, b), q = graph.add_and(p, c);
  const Lit r = graph.add_and(q, a);  // equal to q
  const Lit s = graph.add_and(r, d), t = graph.add_and(lit_not(r), c);
  const Lit u = graph.add_and(d, b), v = graph.add_and(d, c);
  const Lit x = graph.add_and(u, lit_not(v));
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
  WordBuffer scratch, output, carried;
  gpu::AigView view;
  CHECK(rounds.rounds.finish(scratch, output, view, &carried).has_value());
  const auto compact = download(view, graph.num_pis);
  CHECK(compact.num_ands() == 6);
  CHECK_OK(check_topological(compact));
  CHECK(test::truth_tables(compact) == test::truth_tables(graph));
  std::vector<std::uint32_t> words(compact.num_nodes());
  CHECK(cudaMemcpy(words.data(), carried.data(), words.size() * sizeof(std::uint32_t),
                   cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(std::ranges::count(words, kUnchanged | kInfoCarry) == carry);
  CHECK(std::ranges::count(words, kUnchanged) == std::ssize(words) - carry);
  Rounds again;
  CHECK(again.begin(compact, words));
  CHECK(std::ssize(again.listed()) == carry);
}

}  // namespace

int main() {
  listed_roots();
  merged_users();
  commit_in_place();
  return test::finish("test_gpu_followup");
}
