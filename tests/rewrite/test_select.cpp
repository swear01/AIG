// Selection: greedy reference vs claim/win rounds on hand-made conflicts,
// conflict chains and random candidate sets.
#include <algorithm>
#include <cstdint>
#include <print>
#include <random>
#include <vector>

#include "analysis/cpu_executor.hpp"
#include "rewrite/select.hpp"

using namespace aig;

namespace {

int failures = 0;

#define EXPECT(cond, what)                                                  \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::println(stderr, "FAIL line {}: {} ({})", __LINE__, what, #cond); \
      ++failures;                                                           \
    }                                                                       \
  } while (0)

Candidate make(NodeId root, std::int32_t gain, std::vector<NodeId> own, std::vector<NodeId> prot) {
  Candidate c;
  c.root = root;
  c.gain = gain;
  std::sort(own.begin(), own.end());
  std::sort(prot.begin(), prot.end());
  c.own = std::move(own);
  c.prot = std::move(prot);
  return c;
}

using Vec = std::vector<std::uint32_t>;

Vec greedy(const std::vector<Candidate>& c, std::uint32_t n) {
  Selector s;
  Vec out;
  s.greedy(c, n, out);
  return out;
}

// Rounds with thresholds that force the parallel path to the end.
Vec rounds(const std::vector<Candidate>& c, std::uint32_t n, SelectStats* st = nullptr,
           SelectOptions opt = {.min_alive = 1, .min_winners = 0}) {
  Selector s;
  Vec out;
  s.rounds(c, n, out, opt, st);
  return out;
}

void both(const std::vector<Candidate>& c, std::uint32_t n, const Vec& want, const char* what) {
  const Vec g = greedy(c, n);
  const Vec r = rounds(c, n);
  EXPECT(g == want, what);
  EXPECT(r == g, what);
  EXPECT(rounds(c, n, nullptr, {.min_alive = 1000000, .min_winners = 1000}) == g, what);  // pure tail
}

bool conflict(const Candidate& a, const Candidate& b) {
  auto hit = [](const auto& p, const auto& q, NodeId skip) {
    for (NodeId v : p) {
      if (v != skip && std::binary_search(q.begin(), q.end(), v)) return true;
    }
    return false;
  };
  return hit(a.own, b.own, ~0u) || hit(a.own, b.prot, a.root) || hit(b.own, a.prot, b.root);
}

}  // namespace

int main() {
  both({}, 4, {}, "empty");

  // Disjoint candidates are all kept.
  both({make(5, 1, {5}, {1, 2}), make(6, 1, {6}, {3, 4})}, 8, {0, 1}, "disjoint");

  // own/own overlap: the larger gain wins; equal gain -> smaller root.
  both({make(5, 1, {4, 5}, {1}), make(6, 2, {4, 6}, {2})}, 8, {1}, "own-own, gain");
  both({make(5, 1, {4, 5}, {1}), make(6, 1, {4, 6}, {2})}, 8, {0}, "own-own, tie by root");
  EXPECT(rounds({make(6, 1, {5, 6}, {1, 2}), make(7, 1, {5, 7}, {0})}, 8, nullptr,
                {.min_alive = 1, .min_winners = 0, .prefer_smaller_footprint = true}) == Vec{1},
         "claim/win can prefer the candidate touching fewer nodes at equal gain");

  // A zero-gain batch can prefer shallower replacement roots.
  auto earlier = make(6, 0, {5, 6}, {1});
  auto later = make(7, 0, {5, 7}, {2});
  earlier.new_level = 2;
  later.new_level = 3;
  const SelectOptions shallow{.min_alive = 1, .min_winners = 0, .prefer_shallower_roots = true};
  EXPECT(rounds({earlier, later}, 8, nullptr, shallow) == Vec{0},
         "zero-gain priority keeps the shallower replacement");
  later.new_level = earlier.new_level;
  EXPECT(rounds({earlier, later}, 8, nullptr, shallow) == Vec{1},
         "zero-gain priority favors later roots at the same level");

  // B's prot contains A's non-root own node: conflict, A (higher gain) wins.
  both({make(6, 3, {5, 6}, {1}), make(7, 1, {7}, {5, 2})}, 8, {0}, "prot hits own non-root");
  // Same but the higher-gain one is the reader: reader wins, owner drops.
  both({make(6, 1, {5, 6}, {1}), make(7, 3, {7}, {5, 2})}, 8, {1}, "reader wins");

  // B reuses A's root: no conflict even though prot meets own.
  both({make(5, 3, {5}, {1, 2}), make(7, 1, {7}, {5, 3})}, 8, {0, 1}, "reuse of a winner's root");
  // ... but A's root being in B's own is an own/own overlap.
  both({make(5, 3, {5}, {1}), make(7, 1, {5, 7}, {2})}, 8, {0}, "root inside other's own");

  // Dropped candidates do not block later ones: A beats B, B would have beaten C.
  both({make(4, 5, {4}, {1}), make(5, 4, {4, 5}, {2}), make(6, 3, {5, 6}, {3})}, 8, {0, 2},
       "dropped candidate frees the next");

  // Conflict chain: candidate i owns {i, i+1}, gain strictly decreasing, so
  // the claim/win rounds need one round per chain link pair (n/2).
  {
    constexpr std::uint32_t n = 40;
    std::vector<Candidate> c;
    for (std::uint32_t i = 0; i < n; ++i) c.push_back(make(i + 1, static_cast<std::int32_t>(n - i), {i + 1, i + 2}, {0}));
    Vec want;
    for (std::uint32_t i = 0; i < n; i += 2) want.push_back(i);
    both(c, n + 4, want, "chain");
    SelectStats st;
    EXPECT(rounds(c, n + 4, &st) == want, "chain rounds");
    EXPECT(st.rounds == n / 2, "chain needs n/2 rounds");
    // A threshold cuts the rounds short and hands the rest to the tail.
    SelectStats st2;
    EXPECT(rounds(c, n + 4, &st2, {.min_alive = 1, .min_winners = 2}) == want, "chain with tail");
    EXPECT(st2.rounds == 1 && st2.tail_alive > 0, "tail after a thin round");
  }

  // Independent copies of a conflict chain, all with a commonly protected node.
  {
    constexpr std::uint32_t groups = 8192;
    std::vector<Candidate> c;
    c.reserve(4 * groups);
    for (NodeId b = 0; b < 6 * groups; b += 6) {
      c.push_back(make(b + 2, 3, {b + 1, b + 2}, {0}));
      c.push_back(make(b + 3, 2, {b + 3}, {0, b + 1}));
      c.push_back(make(b + 4, 2, {b + 4}, {0, b + 2}));
      c.push_back(make(b + 5, 1, {b + 3, b + 5}, {0}));
    }
    CpuExecutor executor(4);
    Selector selector;
    Vec chosen;
    SelectStats st;
    selector.rounds(c, 6 * groups, chosen, {}, &st, &executor);
    EXPECT(st.rounds >= 2 && st.selected == chosen.size(), "parallel selection recycles claims");
    EXPECT(std::is_sorted(chosen.begin(), chosen.end()), "parallel selection outputs sorted indices");
    EXPECT(std::binary_search(chosen.begin(), chosen.end(), 0u) &&
               std::binary_search(chosen.begin(), chosen.end(), 2u),
           "parallel selection permits protecting another winner's root");
    for (std::uint32_t base = 0; base < c.size(); base += 4) {
      for (std::uint32_t i = base; i < base + 4; ++i) {
        const bool selected = std::binary_search(chosen.begin(), chosen.end(), i);
        bool has_blocker = false;
        for (std::uint32_t j = base; j < base + 4; ++j) {
          if (i != j && std::binary_search(chosen.begin(), chosen.end(), j) && conflict(c[i], c[j])) {
            has_blocker = true;
          }
        }
        EXPECT(selected != has_blocker, "parallel selection is conflict-free and maximal");
      }
    }
  }

  // Random sets: rounds == greedy for several threshold settings.
  {
    std::mt19937 rng(12345);
    for (int iter = 0; iter < 300; ++iter) {
      const std::uint32_t nodes = 12 + rng() % 40;
      const std::uint32_t k = 1 + rng() % 60;
      std::vector<Candidate> c;
      for (std::uint32_t i = 0; i < k; ++i) {
        const NodeId root = 4 + (i * (nodes - 4)) / k;
        if (!c.empty() && c.back().root >= root) continue;  // roots ascending, unique
        std::vector<NodeId> own{root}, prot;
        for (std::uint32_t j = rng() % 4; j > 0; --j) own.push_back(4 + rng() % (nodes - 4));
        for (std::uint32_t j = 1 + rng() % 4; j > 0; --j) prot.push_back(rng() % nodes);
        std::sort(own.begin(), own.end());
        own.erase(std::unique(own.begin(), own.end()), own.end());
        std::sort(prot.begin(), prot.end());
        prot.erase(std::unique(prot.begin(), prot.end()), prot.end());
        // A candidate never lists its own root as protected.
        prot.erase(std::remove(prot.begin(), prot.end(), root), prot.end());
        c.push_back(make(root, 1 + static_cast<std::int32_t>(rng() % 5), own, prot));
      }
      const Vec g = greedy(c, nodes);
      for (SelectOptions o : {SelectOptions{1, 0}, SelectOptions{0, 1000}, SelectOptions{4, 2},
                              SelectOptions{256, 16}}) {
        if (rounds(c, nodes, nullptr, o) != g) {
          std::println(stderr, "FAIL random iter {} opt {} {}", iter, o.min_alive, o.min_winners);
          ++failures;
        }
      }
      // Selected candidates are pairwise conflict-free.
      for (std::size_t a = 0; a < g.size(); ++a) {
        for (std::size_t b = a + 1; b < g.size(); ++b) {
          EXPECT(!conflict(c[g[a]], c[g[b]]), "selected pair conflicts");
        }
      }
    }
  }

  if (failures == 0) std::println("select ok");
  return failures == 0 ? 0 : 1;
}
