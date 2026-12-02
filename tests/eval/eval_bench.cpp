// Timing tool: eval_bench file.aig [repeats]
#include <chrono>
#include <cstdlib>
#include <print>

#include "aig/aiger.hpp"
#include "aig/canon.hpp"
#include "eval/candidate.hpp"

using namespace aig;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  const int repeats = argc > 2 ? std::atoi(argv[2]) : 5;
  auto r = read_aiger_file(argv[1]);
  if (!r) return std::println(stderr, "{}", r.error().message), 1;
  auto c = canonicalize(*r);
  if (!c) return 1;
  const Aig& g = *c;
  Analysis a;
  CutSet cs;
  std::vector<Candidate> out;
  EvalStats st;
  double best = 1e30;
  for (int i = 0; i < repeats; ++i) {
    analyze(g, a);
    enumerate_cuts(g, a, cs);
    const auto t0 = Clock::now();
    evaluate(g, a, cs, a.depth, out, st);
    best = std::min(best, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
  }
  std::println("{} ands={} depth={} eval_ms={:.2f} cands={} gain={} cuts={} subgraphs={} lookups={} cap={}/{} f1={}",
               argv[1], g.num_ands(), a.depth, best, st.candidates, st.total_gain, st.cuts_seen,
               st.subgraphs_tried, st.hash_lookups, st.skipped_mffc_cap_small_cut,
               st.skipped_mffc_cap, st.skipped_fanout1_leaves);
}
