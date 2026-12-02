// Checks the committed ABC rewriting library without ABC:
//  - every subgraph computes its class' canonical function;
//  - for every truth table, the stored permutation and phases map the cut
//    leaves so that the canonical function reproduces the truth table, and
//    instantiating every subgraph of its class through the runtime code
//    rebuilds the original 16-bit function;
//  - the checks above do catch a swapped permutation or dropped phase.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "rwr/rwr.hpp"

namespace {

using aig::rwr::NpnInfo;
using aig::rwr::Subgraph;

int g_failures = 0;

#define CHECK(cond, ...)                                       \
  do {                                                         \
    if (!(cond)) {                                             \
      if (++g_failures <= 20) {                                \
        std::fprintf(stderr, "%s:%d: ", __FILE__, __LINE__);   \
        std::fprintf(stderr, __VA_ARGS__);                     \
        std::fputc('\n', stderr);                              \
      }                                                        \
    }                                                          \
  } while (0)

// Minimal AIG for the test: node 0 = constant false, nodes 1..4 = cut leaves,
// AND nodes appended by make_and. Literals are AIGER-style.
struct MiniAig {
  std::vector<std::uint16_t> truth{0, 0xAAAA, 0xCCCC, 0xF0F0, 0xFF00};
  std::size_t num_ands = 0;
  std::uint16_t eval(std::uint32_t lit) const {
    const std::uint16_t v = truth.at(lit >> 1);
    return (lit & 1u) ? static_cast<std::uint16_t>(~v) : v;
  }
  std::uint32_t make_and(std::uint32_t a, std::uint32_t b) {
    truth.push_back(eval(a) & eval(b));
    ++num_ands;
    return static_cast<std::uint32_t>(truth.size() - 1) << 1;
  }
  static constexpr std::array<std::uint32_t, 4> kLeaves{2, 4, 6, 8};
};

// Evaluates the truth table `f` (over canonical inputs) with each input
// replaced by the truth table in[i].
std::uint16_t compose(std::uint16_t f, const std::array<std::uint16_t, 4>& in) {
  std::uint16_t out = 0;
  for (int m = 0; m < 16; ++m) {
    int idx = 0;
    for (int i = 0; i < 4; ++i) idx |= ((in[i] >> m) & 1) << i;
    out |= static_cast<std::uint16_t>(((f >> idx) & 1) << m);
  }
  return out;
}

// Applies the NPN transform of `info` to the canonical function. With the
// correct table this returns the original truth table.
std::uint16_t apply_npn(const NpnInfo& info, const std::array<std::uint8_t, 4>& perm,
                        std::uint8_t phase) {
  std::array<std::uint16_t, 4> in{};
  for (int i = 0; i < 4; ++i) {
    in[i] = aig::rwr::kVarTruth[perm[i]];
    if ((phase >> i) & 1) in[i] = static_cast<std::uint16_t>(~in[i]);
  }
  std::uint16_t f = compose(aig::rwr::class_truth(info.cls), in);
  if ((phase >> 4) & 1) f = static_cast<std::uint16_t>(~f);
  return f;
}

std::size_t min_nodes(std::uint16_t truth) {
  std::size_t best = SIZE_MAX;
  for (const Subgraph& g : aig::rwr::class_subgraphs(aig::rwr::npn_lookup(truth).cls))
    best = std::min(best, g.nodes.size());
  return best;
}

void check_structure() {
  std::size_t total = 0, nonempty = 0;
  for (int c = 0; c < aig::rwr::kNumClasses; ++c) {
    const auto cls = static_cast<std::uint8_t>(c);
    const auto graphs = aig::rwr::class_subgraphs(cls);
    total += graphs.size();
    nonempty += !graphs.empty();
    CHECK(aig::rwr::npn_lookup(aig::rwr::class_truth(cls)).cls == cls,
          "class %d representative maps to another class", c);
    for (std::size_t k = 0; k < graphs.size(); ++k) {
      const Subgraph& g = graphs[k];
      std::size_t idx = aig::rwr::kSubgraphFirstNode;
      for (const auto& n : g.nodes) {
        CHECK((n.lit0 >> 1) < idx && (n.lit1 >> 1) < idx,
              "class %d subgraph %zu: forward reference", c, k);
        ++idx;
      }
      CHECK((g.root >> 1) < idx, "class %d subgraph %zu: bad root", c, k);
      CHECK(aig::rwr::subgraph_truth(g) == aig::rwr::class_truth(cls),
            "class %d subgraph %zu computes 0x%04X, class function 0x%04X", c, k,
            aig::rwr::subgraph_truth(g), aig::rwr::class_truth(cls));
    }
  }
  std::printf("classes with subgraphs: %zu of %d, subgraphs: %zu\n", nonempty,
              aig::rwr::kNumClasses, total);
  CHECK(total > 0, "no subgraphs");
}

void check_all_truths() {
  std::size_t instantiated = 0, stale = 0;
  for (int t = 0; t < aig::rwr::kNumTruths; ++t) {
    const int failures_before = g_failures;
    const auto truth = static_cast<std::uint16_t>(t);
    const NpnInfo info = aig::rwr::npn_lookup(truth);
    CHECK(info.cls < aig::rwr::kNumClasses && info.perm < aig::rwr::kNumPerms &&
              info.phase < 32,
          "0x%04X: entry out of range", t);
    if (g_failures != failures_before) continue;
    const auto& perm = aig::rwr::permutation(info.perm);
    if (info.cls == 0 && truth != 0x0000 && truth != 0xFFFF) {
      // ABC quirk (see aig::rwr::npn_lookup): the complement of a class
      // representative keeps pMap = 0. Its permutation and phase are still
      // those of the representative ~truth.
      ++stale;
      int owner = -1;
      for (int c = 1; c < aig::rwr::kNumClasses; ++c)
        if (aig::rwr::class_truth(static_cast<std::uint8_t>(c)) == static_cast<std::uint16_t>(~truth))
          owner = c;
      CHECK(owner > 0, "0x%04X: class 0 but not the complement of a representative", t);
      if (owner > 0) {
        NpnInfo fixed = info;
        fixed.cls = static_cast<std::uint8_t>(owner);
        CHECK(apply_npn(fixed, perm, info.phase) == truth, "0x%04X: stale entry transform", t);
      }
    } else {
      CHECK(apply_npn(info, perm, info.phase) == truth, "0x%04X: NPN transform does not invert", t);
    }

    const auto graphs = aig::rwr::class_subgraphs(info.cls);
    for (std::size_t k = 0; k < graphs.size(); ++k) {
      MiniAig aig;
      const std::uint32_t out = aig::rwr::instantiate_for_truth(
          truth, k, MiniAig::kLeaves,
          [&](std::uint32_t a, std::uint32_t b) { return aig.make_and(a, b); });
      CHECK(aig.eval(out) == truth, "0x%04X subgraph %zu: instantiated 0x%04X", t, k,
            aig.eval(out));
      CHECK(aig.num_ands == graphs[k].nodes.size(), "0x%04X subgraph %zu: AND count", t, k);
      ++instantiated;
    }
  }
  std::printf("instantiated %zu (truth, subgraph) pairs\n", instantiated);
  CHECK(stale == 221, "%zu stale class-0 entries, ABC has 221", stale);
}

// The round-trip check must notice a wrong permutation direction or a lost
// phase; otherwise it would not test anything.
void check_detects_mistakes() {
  int inverse_perm_bad = 0, no_input_phase_bad = 0, no_output_phase_bad = 0;
  for (int t = 0; t < aig::rwr::kNumTruths; ++t) {
    const auto truth = static_cast<std::uint16_t>(t);
    const NpnInfo info = aig::rwr::npn_lookup(truth);
    if (info.cls == 0) continue;  // constants and the stale entries
    const auto& perm = aig::rwr::permutation(info.perm);
    std::array<std::uint8_t, 4> inv{};
    for (std::uint8_t i = 0; i < 4; ++i) inv[perm[i]] = i;
    inverse_perm_bad += apply_npn(info, inv, info.phase) != truth;
    no_input_phase_bad += apply_npn(info, perm, info.phase & 0x10) != truth;
    no_output_phase_bad += apply_npn(info, perm, info.phase & 0x0F) != truth;
  }
  CHECK(inverse_perm_bad > 0, "inverse permutation not detected");
  CHECK(no_input_phase_bad > 0, "dropped input phase not detected");
  CHECK(no_output_phase_bad > 0, "dropped output phase not detected");
}

void check_known_classes() {
  // 0x000F = !c & !d: 2-input AND class, one AND.
  CHECK(min_nodes(0x000F) == 1, "0x000F: smallest subgraph has %zu ANDs", min_nodes(0x000F));
  // 0x0FF0 = c ^ d: XOR class, three ANDs.
  CHECK(min_nodes(0x0FF0) == 3, "0x0FF0: smallest subgraph has %zu ANDs", min_nodes(0x0FF0));
  // Constants go to class 0, which has no subgraphs (0/1-leaf cuts never
  // reach the library).
  CHECK(aig::rwr::npn_lookup(0x0000).cls == 0 && aig::rwr::npn_lookup(0xFFFF).cls == 0,
        "constant class");
  CHECK(aig::rwr::class_subgraphs(0).empty(), "class 0 has subgraphs");
}

}  // namespace

int main() {
  check_structure();
  check_all_truths();
  check_detects_mistakes();
  check_known_classes();
  if (g_failures) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::puts("rwr_lib_test: OK");
  return 0;
}
