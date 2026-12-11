// Conflict selection must reach the result of taking candidates one at a time in rank order.
#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>
#include <cuda_runtime.h>

#include "choose.cuh"
#include "test_util.hpp"

namespace {

using namespace aig;
using gpu::detail::kOwn, gpu::detail::kOwnNonRoot, gpu::detail::kProt;

using Full = gpu::detail::SelectionCandidate<4, 4>;
struct Deferred : Full {
  static constexpr bool kDeferRecords = true;
};

Full candidate(NodeId root, std::int32_t gain, std::vector<NodeId> own, std::vector<NodeId> prot) {
  Full c{};
  c.replacement.match.root = root;
  c.replacement.match.gain = gain;
  c.own[c.own_count++] = root;
  for (const auto v : own) c.own[c.own_count++] = v;
  for (const auto v : prot) c.prot[c.prot_count++] = v;
  return c;
}

// The reference: visit candidates by gain, then root, and keep those no kept one blocks.
std::vector<bool> greedy(std::uint32_t nodes, const std::vector<Full>& all) {
  std::vector<std::uint32_t> order;
  for (std::uint32_t i = 0; i < all.size(); ++i) {
    if (all[i].replacement.match.gain >= 0) order.push_back(i);
  }
  std::ranges::sort(order, [&](auto a, auto b) {
    const auto x = all[a].replacement.match, y = all[b].replacement.match;
    return x.gain != y.gain ? x.gain > y.gain : x.root < y.root;
  });
  std::vector<unsigned> taken(nodes);
  std::vector<bool> kept(nodes);
  for (const auto i : order) {
    const auto& c = all[i];
    const auto root = c.replacement.match.root;
    bool blocked = false;
    for (unsigned k = 0; k < c.own_count; ++k)
      blocked |= (taken[c.own[k]] & (c.own[k] == root ? kOwn : kOwn | kProt)) != 0;
    for (unsigned k = 0; k < c.prot_count; ++k) blocked |= (taken[c.prot[k]] & kOwnNonRoot) != 0;
    if (blocked) continue;
    kept[root] = true;
    for (unsigned k = 0; k < c.own_count; ++k)
      taken[c.own[k]] |= c.own[k] == root ? kOwn : kOwn | kOwnNonRoot;
    for (unsigned k = 0; k < c.prot_count; ++k) taken[c.prot[k]] |= kProt;
  }
  return kept;
}

struct Selection {
  std::vector<bool> kept;
  std::uint32_t winners = 0, waves = 0;
};

// `size` is the candidate capacity. Spare capacity lets the open candidates be listed.
template <class Candidate>
Selection select(std::uint32_t nodes, const std::vector<Full>& all, std::uint32_t size) {
  Selection out;
  const auto used = static_cast<std::uint32_t>(all.size());
  Candidate* device = nullptr;
  std::uint32_t* counts = nullptr;  // candidate count, winner count
  CHECK(cudaMalloc(&device, size * sizeof(Candidate)) == cudaSuccess);
  CHECK(cudaMalloc(&counts, 2 * sizeof(*counts)) == cudaSuccess);
  const std::uint32_t initial[2] = {used, 0};
  CHECK(cudaMemcpy(device, all.data(), used * sizeof(Full), cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(counts, initial, sizeof(initial), cudaMemcpyHostToDevice) == cudaSuccess);
  {
    gpu::detail::WordBuffer claims, records;
    gpu::SelectedView view;
    CHECK(gpu::detail::choose_candidates(nodes, size, device, counts, counts + 1, claims, records,
                                         true, view, nullptr));
    std::vector<std::uint32_t> by_root(nodes);
    CHECK(cudaMemcpy(by_root.data(), view.winner_by_root, nodes * sizeof(std::uint32_t),
                     cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(&out.winners, view.count, sizeof(out.winners), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    for (const auto index : by_root) out.kept.push_back(index != 0);
    out.waves = view.waves;
    if constexpr (!Candidate::kDeferRecords) {
      // Gathered records keep the order of the winner indices.
      std::vector<gpu::ReplacementRecord> gathered(out.winners);
      if (out.winners != 0) {
        CHECK(cudaMemcpy(gathered.data(), view.records, out.winners * sizeof(gathered[0]),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
      }
      for (std::uint32_t i = 0; i < out.winners; ++i)
        CHECK(by_root[gathered[i].match.root] == i + 1);
    }
  }
  cudaFree(device);
  cudaFree(counts);
  return out;
}

// Candidate i shares one owned node with i - 1 and one with i + 1, and lower roots rank
// first. Each wave keeps one more even candidate and only then frees the one after it.
void blocking_chain() {
  constexpr std::uint32_t n = 40;
  const std::uint32_t nodes = 2 * n + 2;
  std::vector<Full> chain;
  for (std::uint32_t i = 0; i < n; ++i)
    chain.push_back(candidate(1 + i, 0, {n + 1 + i, n + 2 + i}, {}));
  const auto expected = greedy(nodes, chain);
  for (std::uint32_t i = 0; i < n; ++i) CHECK(expected[1 + i] == (i % 2 == 0));
  // Without spare capacity the open list does not fit and every wave visits all candidates.
  for (const auto size : {n, 4 * n}) {
    const auto full = select<Full>(nodes, chain, size);
    CHECK(full.kept == expected);
    CHECK(full.winners == n / 2);
    // One winner per wave, then the wave that adds none.
    CHECK(full.waves == n / 2 + 1);
    const auto deferred = select<Deferred>(nodes, chain, size);
    CHECK(deferred.kept == expected && deferred.winners == n / 2 && deferred.waves == n / 2 + 1);
  }
}

// A long chain reaches the greedy result however many waves it takes: one winner per wave,
// then the wave that adds none.
void long_chain() {
  const std::uint32_t n = 8256;
  std::vector<Full> chain;
  for (std::uint32_t i = 0; i < n; ++i)
    chain.push_back(candidate(1 + i, 0, {n + 1 + i, n + 2 + i}, {}));
  const auto expected = greedy(2 * n + 2, chain);
  for (const auto size : {n, 4 * n}) {
    const auto result = select<Deferred>(2 * n + 2, chain, size);
    CHECK(result.kept == expected);
    CHECK(result.winners == n / 2 && result.waves == n / 2 + 1);
    const auto full = select<Full>(2 * n + 2, chain, size);
    CHECK(full.kept == expected && full.winners == n / 2);
  }
}

void settles_early() {
  // Disjoint candidates all win in the first wave and leave nothing open.
  std::vector<Full> apart;
  for (std::uint32_t i = 0; i < 8; ++i) apart.push_back(candidate(1 + i, 1, {20 + i}, {40 + i}));
  const auto result = select<Full>(64, apart, 8);
  CHECK(result.winners == 8 && result.waves == 3);
  // A negative gain never enters the selection.
  const auto none = select<Full>(64, {candidate(1, -1, {2}, {})}, 1);
  CHECK(none.winners == 0 && none.waves == 3);
}

void random_conflicts() {
  std::mt19937 rng(7);
  for (unsigned trial = 0; trial < 40; ++trial) {
    const std::uint32_t nodes = 64 + rng() % 400;
    const std::uint32_t n = nodes / 2;
    std::vector<Full> all;
    // Neighbouring roots share nodes, so losses propagate along the ID order.
    for (std::uint32_t i = 0; i < n; ++i) {
      const auto near = [&] { return static_cast<NodeId>(n + (i + rng() % 5) % (nodes - n)); };
      std::vector<NodeId> own, prot;
      for (unsigned k = rng() % 4; k > 0; --k) own.push_back(near());
      for (unsigned k = rng() % 5; k > 0; --k) prot.push_back(near());
      all.push_back(candidate(i, static_cast<std::int32_t>(rng() % 3) - (rng() % 8 == 0), own, prot));
    }
    const auto expected = greedy(nodes, all);
    const auto winners = static_cast<std::uint32_t>(std::ranges::count(expected, true));
    for (const auto size : {n, 4 * n}) {
      const auto full = select<Full>(nodes, all, size);
      CHECK(full.kept == expected && full.winners == winners);
      const auto deferred = select<Deferred>(nodes, all, size);
      CHECK(deferred.kept == expected && deferred.winners == winners);
    }
  }
}

}  // namespace

int main() {
  blocking_chain();
  settles_early();
  long_chain();
  random_conflicts();
  return aig::test::finish("test_gpu_selection");
}
