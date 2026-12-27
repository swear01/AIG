// pair_slice: merges the equal logic of two AIGER files and writes what is left for a CEC tool.
// step_check.sh runs it on every step; see merge.hpp for why the result can be trusted.
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <print>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "aig/aiger.hpp"
#include "merge.hpp"

namespace {

constexpr int kEquivalent = 0;
constexpr int kOpen = 1;
constexpr int kBadInput = 2;
constexpr int kSelfCheckFailed = 3;

constexpr unsigned kCutsPerNode = 8;

constexpr std::string_view kUsage =
    "usage: pair_slice A.aig B.aig PREFIX K...\n"
    "Merges the equal logic of A and B. When some outputs stay open, writes for every K the logic\n"
    "above them as PREFIX.kK.a.aig and PREFIX.kK.b.aig: the part A and B do not share plus K\n"
    "levels below it (0 to 250), with free inputs underneath. If those two files are equivalent,\n"
    "so are A and B; if they are not, nothing is known.\n"
    "Exit status: 0 A and B are equivalent, 1 outputs stay open, 2 bad usage or input,\n"
    "3 self-check failed.\n";

int run(int argc, char** argv) {
  using namespace aig::step_check;
  std::vector<unsigned> levels;
  for (int i = 4; i < argc; ++i) {
    const std::string_view text = argv[i];
    unsigned k = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), k);
    if (error != std::errc{} || end != text.data() + text.size() || k > kMaxSharedLevels) {
      std::println(stderr, "error: invalid K '{}'", text);
      return kBadInput;
    }
    levels.push_back(k);
  }
  if (levels.empty()) {
    std::print(stderr, "{}", kUsage);
    return kBadInput;
  }

  aig::Aig graphs[2];
  for (int side = 0; side < 2; ++side) {
    auto read = aig::parse_aiger_file(argv[1 + side]);
    if (!read) {
      std::println(stderr, "error: {}: {}", argv[1 + side], read.error().message);
      return kBadInput;
    }
    graphs[side] = std::move(*read);
  }
  const auto& [a, b] = graphs;
  if (a.num_pis != b.num_pis || a.num_pos() != b.num_pos()) {
    std::println(stderr, "error: interfaces differ: {} inputs and {} outputs against {} and {}",
                 a.num_pis, a.num_pos(), b.num_pis, b.num_pos());
    return kBadInput;
  }

  // Literal sets alone settle a balance step in a fraction of the time and memory.
  for (const unsigned cuts : {0u, kCutsPerNode}) {
    const MergedPair pair = merge_pair(a, b, cuts);
    const std::size_t mismatches = count_mismatches(a, pair.map_a, pair.graph) +
                                   count_mismatches(b, pair.map_b, pair.graph);
    if (mismatches != 0) {
      std::println(stderr, "error: self-check failed: {} mismatches", mismatches);
      return kSelfCheckFailed;
    }
    const auto open = pair.open_outputs();
    std::println("cuts={} ands={},{} merged={} open={}/{}", cuts, a.num_ands(), b.num_ands(),
                 pair.graph.num_ands(), open.size(), a.num_pos());
    if (open.empty()) return kEquivalent;
    if (cuts == 0) continue;
    for (const unsigned k : levels) {
      const Slices slices = slice(pair, open, k);
      std::println("k={} inputs={} ands={},{}", k, slices.a.num_pis, slices.a.num_ands(),
                   slices.b.num_ands());
      const std::string prefix = std::string(argv[3]) + ".k" + std::to_string(k);
      for (const bool side_b : {false, true}) {
        const std::string path = prefix + (side_b ? ".b.aig" : ".a.aig");
        if (auto ok = aig::write_aiger_file(side_b ? slices.b : slices.a, path); !ok) {
          std::println(stderr, "error: {}", ok.error().message);
          return kBadInput;
        }
      }
    }
  }
  return kOpen;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::println(stderr, "error: {}", e.what());
    return kBadInput;
  }
}
