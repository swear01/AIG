// Minimal helpers shared by the aig_core tests (no test framework).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <print>
#include <random>
#include <string>
#include <vector>

#include "aig/aig.hpp"

namespace aig::test {

inline int g_failures = 0;

#define CHECK(...)                                                        \
  do {                                                                    \
    if (!(__VA_ARGS__)) {                                                  \
      std::println(stderr, "{}:{}: CHECK failed: {}", __FILE__, __LINE__, \
                   #__VA_ARGS__);                                              \
      ++::aig::test::g_failures;                                          \
    }                                                                     \
  } while (0)

// Like CHECK for a Result; prints the error message on failure.
#define CHECK_OK(res)                                                       \
  do {                                                                      \
    auto&& aig_res = (res);                                                 \
    if (!aig_res) {                                                         \
      std::println(stderr, "{}:{}: CHECK_OK failed: {}: {}", __FILE__,      \
                   __LINE__, #res, aig_res.error().message);                \
      ++::aig::test::g_failures;                                            \
    }                                                                       \
  } while (0)

// Expects a failed Result whose error has the given code (no UB if it succeeds).
#define CHECK_ERR(res, errcode)                                             \
  do {                                                                      \
    auto&& aig_res = (res);                                                 \
    CHECK(!aig_res && aig_res.error().code == (errcode));                   \
  } while (0)

inline int finish(const char* name) {
  if (g_failures != 0) {
    std::println(stderr, "{}: {} check(s) failed", name, g_failures);
    return 1;
  }
  std::println("{}: ok", name);
  return 0;
}

// Bit-parallel simulation: pi_words[i] holds 64 patterns of PI i.
// Returns one word per PO.
inline std::vector<std::uint64_t> simulate(
    const Aig& g, const std::vector<std::uint64_t>& pi_words) {
  std::vector<std::uint64_t> v(g.num_nodes(), 0);
  for (std::uint32_t i = 0; i < g.num_pis; ++i) v[i + 1] = pi_words[i];
  auto val = [&](Lit l) { return lit_is_complement(l) ? ~v[lit_id(l)] : v[lit_id(l)]; };
  for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) {
    v[id] = val(g.fanin0[id]) & val(g.fanin1[id]);
  }
  std::vector<std::uint64_t> out;
  out.reserve(g.pos.size());
  for (Lit po : g.pos) out.push_back(val(po));
  return out;
}

// Full truth table of every PO (2^num_pis rows, packed in 64-bit words).
// Requires num_pis <= 16.
inline std::vector<std::vector<std::uint64_t>> truth_tables(const Aig& g) {
  const std::uint32_t n = g.num_pis;
  const std::uint64_t rows = std::uint64_t{1} << n;
  const std::uint64_t words = (rows + 63) / 64;
  std::vector<std::vector<std::uint64_t>> tt(g.pos.size(),
                                             std::vector<std::uint64_t>(words));
  std::vector<std::uint64_t> pi(n);
  for (std::uint64_t w = 0; w < words; ++w) {
    for (std::uint32_t i = 0; i < n; ++i) {
      std::uint64_t word = 0;
      for (std::uint64_t b = 0; b < 64; ++b) {
        const std::uint64_t row = w * 64 + b;
        if (row < rows && ((row >> i) & 1u)) word |= std::uint64_t{1} << b;
      }
      pi[i] = word;
    }
    auto out = simulate(g, pi);
    const std::uint64_t mask =
        rows - w * 64 >= 64 ? ~std::uint64_t{0}
                            : (std::uint64_t{1} << (rows - w * 64)) - 1;
    for (std::size_t o = 0; o < out.size(); ++o) tt[o][w] = out[o] & mask;
  }
  return tt;
}

inline Aig disjunction_with_shared_factors() {
  Aig g = Aig::with_inputs(6);
  const Lit a = lit_not(g.pi_lit(0)), b = g.pi_lit(1);
  const Lit c = g.pi_lit(2), d = g.pi_lit(3);
  const Lit e = g.pi_lit(4), f = lit_not(g.pi_lit(5));
  const Lit ac = g.add_and(a, c), bd = g.add_and(b, d);
  const Lit ae = g.add_and(a, e), bf = g.add_and(b, f);
  const Lit left = g.add_and(ac, bd), right = g.add_and(ae, bf);
  g.add_po(lit_not(g.add_and(lit_not(left), lit_not(right))));

  // Reuse the later (c&d)|(e&f) and the common a&b. Keep the original
  // pair products live as well, so only the two branch ANDs can disappear.
  const Lit cd = g.add_and(c, d), ef = g.add_and(e, f);
  g.add_po(lit_not(g.add_and(lit_not(cd), lit_not(ef))));
  g.add_po(g.add_and(a, b));
  g.add_po(ac);
  g.add_po(bd);
  g.add_po(ae);
  g.add_po(bf);
  return g;
}

// Random topological AIG with constant fanins, repeated pairs and dangling
// nodes so that canonicalization has work to do.
inline Aig random_aig(std::mt19937_64& rng, std::uint32_t pis, std::uint32_t ands,
                      std::uint32_t pos) {
  Aig g = Aig::with_inputs(pis);
  auto pick = [&]() -> Lit {
    const NodeId n = g.num_nodes();
    std::uint64_t r = rng();
    NodeId id;
    if (r % 16 == 0) {
      id = 0;  // constant
    } else if (r % 4 == 0 && n > pis + 1) {
      id = n - 1 - static_cast<NodeId>((r >> 8) % std::min<NodeId>(4, n - pis - 1));
    } else {
      id = static_cast<NodeId>((r >> 8) % n);
    }
    return make_lit(id, (r >> 40) & 1u);
  };
  for (std::uint32_t k = 0; k < ands; ++k) {
    Lit a = pick();
    Lit b = (rng() % 8 == 0) ? lit_not_cond(a, rng() & 1u) : pick();
    if (rng() % 10 == 0 && g.num_ands() > 0) {
      // repeat an earlier AND, possibly swapped
      const NodeId prev = g.first_and() + static_cast<NodeId>(rng() % g.num_ands());
      a = g.fanin1[prev];
      b = g.fanin0[prev];
    }
    g.add_and(a, b);
  }
  for (std::uint32_t k = 0; k < pos; ++k) {
    const NodeId id = static_cast<NodeId>(rng() % g.num_nodes());
    g.add_po(make_lit(id, rng() & 1u));
  }
  return g;
}

}  // namespace aig::test
