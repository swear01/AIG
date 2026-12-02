// cut_bench file.aig [repeats]: times analyze() and enumerate_cuts().
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <print>

#include "aig/aiger.hpp"
#include "analysis/analysis.hpp"

int main(int argc, char** argv) {
  const int reps = argc > 2 ? std::atoi(argv[2]) : 5;
  if (argc < 2 || reps < 1) {
    std::println(stderr, "usage: cut_bench file.aig [repeats >= 1]");
    return 2;
  }
  auto g = aig::read_aiger_file(argv[1]);
  if (!g) {
    std::println(stderr, "{}", g.error().message);
    return 1;
  }
  using clk = std::chrono::steady_clock;
  aig::Analysis a;
  aig::CutSet cs;
  double best_a = 1e9, best_c = 1e9;
  for (int i = 0; i < reps; ++i) {
    auto t0 = clk::now();
    aig::analyze(*g, a);
    auto t1 = clk::now();
    aig::enumerate_cuts(*g, a, cs);
    auto t2 = clk::now();
    best_a = std::min(best_a, std::chrono::duration<double, std::milli>(t1 - t0).count());
    best_c = std::min(best_c, std::chrono::duration<double, std::milli>(t2 - t1).count());
  }
  std::println("{} ands={} depth={} cuts={} analyze_ms={:.2f} cuts_ms={:.2f}", argv[1],
               g->num_ands(), a.depth, cs.cuts.size(), best_a, best_c);
}
