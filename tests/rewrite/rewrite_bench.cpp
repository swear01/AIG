// Timing tool: rewrite_bench file.aig [repeats] [rounds] [--max-depth D] [-z]
// Prints aggregate round timings and counts for the fastest repeat.
#include <charconv>
#include <cstdint>
#include <limits>
#include <optional>
#include <print>
#include <string_view>
#include <utility>
#include <vector>

#include "aig/aiger.hpp"
#include "rewrite/rewrite.hpp"

using namespace aig;

namespace {

bool parse_uint(std::string_view arg, std::uint32_t& value) {
  const auto* end = arg.data() + arg.size();
  const auto result = std::from_chars(arg.data(), end, value);
  return result.ec == std::errc{} && result.ptr == end;
}

int usage() {
  std::println(stderr, "usage: rewrite_bench file.aig [repeats] [rounds] [--max-depth D] [-z]\n"
                       "  rounds 0 runs until no ANDs are removed. D must be at least the input depth.");
  return 2;
}

struct Sample {
  std::vector<std::uint32_t> ands;
  std::uint32_t depth = 0;
  std::uint64_t total_ns = 0, analyze_ns = 0, cuts_ns = 0, eval_ns = 0, select_ns = 0;
  std::uint64_t commit_ns = 0, canon_ns = 0;
  std::uint64_t candidates = 0, chosen = 0, committed = 0, dropped_cycles = 0;
  std::uint64_t depth_retries = 0, depth_dropped = 0, depth_fallback = 0;
  std::uint64_t depth_fallback_dropped = 0;

  void add(const RewriteStats& st) {
    total_ns += st.total_ns;
    analyze_ns += st.analyze_ns;
    cuts_ns += st.cuts_ns;
    eval_ns += st.eval_ns;
    select_ns += st.select_ns;
    commit_ns += st.commit.total_ns;
    canon_ns += st.commit.canon_ns;
    candidates += st.candidates;
    chosen += st.select.selected;
    committed += st.commit.committed;
    dropped_cycles += st.commit.dropped;
    depth_retries += st.commit.depth_retries;
    depth_dropped += st.commit.depth_dropped;
    depth_fallback += st.commit.depth_fallback;
    depth_fallback_dropped += st.commit.depth_fallback_dropped;
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return usage();
  std::uint32_t repeats = 5, rounds = 1;
  std::optional<std::uint32_t> cap;
  bool zero_gain = false;
  int positional = 0;
  for (int i = 2; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "-z" || arg == "--zero-gain") {
      zero_gain = true;
    } else if (arg == "--max-depth") {
      if (cap || ++i == argc || !parse_uint(argv[i], cap.emplace())) return usage();
    } else {
      if (positional == 2 || !parse_uint(arg, positional++ == 0 ? repeats : rounds)) return usage();
    }
  }
  if (repeats == 0) return usage();

  auto input = read_aiger_file(argv[1]);
  if (!input) return std::println(stderr, "{}", input.error().message), 1;
  const auto d = cap.value_or(depth(*input));
  RewriteEngine eng;
  Sample best;
  best.total_ns = std::numeric_limits<std::uint64_t>::max();
  for (std::uint32_t i = 0; i < repeats; ++i) {
    Aig g = *input;
    Sample sample;
    sample.ands.push_back(g.num_ands());
    for (std::uint32_t k = 0; rounds == 0 || k < rounds; ++k) {
      RewriteStats st;
      auto out = eng.round(g, d, &st, zero_gain);
      if (!out) return std::println(stderr, "{}", out.error().message), 1;
      // A rejected round still contributes to the cost of convergence.
      sample.add(st);
      const bool progress = out->num_ands() < g.num_ands();
      // In convergence mode keep the same result as the CLI. Positive round
      // limits still run the requested number to time each round.
      if (rounds == 0 && k != 0 && out->num_ands() > g.num_ands()) break;
      g = std::move(*out);
      sample.ands.push_back(g.num_ands());
      if (rounds == 0 && !progress) break;
    }
    if (sample.total_ns < best.total_ns) {
      sample.depth = depth(g);
      best = std::move(sample);
    }
  }

  const auto ms = [](std::uint64_t ns) { return static_cast<double>(ns) / 1e6; };
  const double retained = best.chosen == 0 ? 100.0 :
      100.0 * static_cast<double>(best.committed) / static_cast<double>(best.chosen);
  std::print("{} total={:.2f}ms analyze={:.2f} cuts={:.2f} eval={:.2f} select={:.2f} "
             "commit={:.2f} (canon {:.2f}) cands={} chosen={} dropped_cycles={} committed={} "
             "retained={:.2f}% depth_retries={} depth_dropped={} depth_fallback={} depth_fallback_dropped={} "
             "depth={} bound={} ands:",
             argv[1], ms(best.total_ns), ms(best.analyze_ns), ms(best.cuts_ns), ms(best.eval_ns),
             ms(best.select_ns), ms(best.commit_ns), ms(best.canon_ns), best.candidates, best.chosen,
             best.dropped_cycles, best.committed, retained, best.depth_retries, best.depth_dropped,
             best.depth_fallback, best.depth_fallback_dropped, best.depth, d);
  for (auto a : best.ands) std::print(" {}", a);
  std::println("");
}
