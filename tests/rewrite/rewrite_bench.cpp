// Timing tool: rewrite_bench file.aig [repeats] [rounds]
// Runs `rounds` successive rounds (default 1) per repeat; prints the best
// total of each phase for round 1 and the AND count after every round.
#include <cstdint>
#include <cstdlib>
#include <print>
#include <utility>
#include <vector>

#include "aig/aiger.hpp"
#include "rewrite/rewrite.hpp"

using namespace aig;

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  const int repeats = argc > 2 ? std::atoi(argv[2]) : 5;
  const int rounds = argc > 3 ? std::atoi(argv[3]) : 1;
  if (repeats <= 0 || rounds <= 0) return 2;
  auto r = read_aiger_file(argv[1]);
  if (!r) return std::println(stderr, "{}", r.error().message), 1;
  auto c = canonicalize(*r);
  if (!c) return std::println(stderr, "{}", c.error().message), 1;
  const std::uint32_t d = depth(*c);
  RewriteEngine eng;
  RewriteStats best;
  best.total_ns = ~std::uint64_t{0};
  std::vector<std::uint32_t> ands;
  for (int i = 0; i < repeats; ++i) {
    Aig g = *c;
    ands.assign(1, g.num_ands());
    for (int k = 0; k < rounds; ++k) {
      RewriteStats st;
      auto o = eng.round(g, d, &st);
      if (!o) return std::println(stderr, "{}", o.error().message), 1;
      if (k == 0 && st.total_ns < best.total_ns) best = st;
      g = std::move(*o);
      ands.push_back(g.num_ands());
    }
  }
  auto ms = [](std::uint64_t ns) { return static_cast<double>(ns) / 1e6; };
  std::print("{} total={:.2f}ms analyze={:.2f} cuts={:.2f} eval={:.2f} select={:.2f} commit={:.2f} (canon {:.2f}) cands={} chosen={} dropped_cycles={} committed={} depth_fallback={} ands:",
             argv[1], ms(best.total_ns), ms(best.analyze_ns), ms(best.cuts_ns), ms(best.eval_ns),
             ms(best.select_ns), ms(best.commit.total_ns), ms(best.commit.canon_ns),
             best.candidates, best.select.selected, best.commit.dropped, best.commit.committed,
             best.commit.depth_fallback);
  for (auto a : ands) std::print(" {}", a);
  std::println("");
}
