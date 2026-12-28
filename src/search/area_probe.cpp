// Offline check of the joint area moves (issue #163): what do they save once single moves have
// run dry? From one circuit, single moves run for WARM CPU seconds; the best result is the start
// of both arms, which run for EXTRA CPU seconds each at the same depth limit.
// area-probe CIRCUIT DEPTH SEED WARM EXTRA FIRST(0: single first) [NAME=X...]
// Prints: ANDs of the circuit, after WARM, and per arm after 1/4, 1/2 and all of EXTRA.
#include <ctime>
#include <iostream>
#include <string>

#include "aig/aiger.hpp"
#include "search/engine.hpp"
#include "search/search.hpp"

namespace {
using namespace aig;

double cpu() {
  timespec t{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return static_cast<double>(t.tv_sec) + 1e-9 * static_cast<double>(t.tv_nsec);
}

// The area phase of the search: walk until dry, then start again from the last smallest circuit.
Aig walk(search::Engine& e, const Aig& start, int depth, const search::Settings& cfg, double seconds,
         std::array<std::uint32_t, 3>& marks) {
  const double from = cpu();
  Aig best = start;
  int mark = 0;
  const auto update = [&] {
    const double share = (cpu() - from) / seconds;
    while (mark < 3 && share >= (mark == 0 ? 0.25 : mark == 1 ? 0.5 : 1.0)) marks[mark++] = best.num_ands();
    return mark < 3;
  };
  while (update()) {
    e.load(best);
    int low = e.area();
    const int uphill = static_cast<int>(cfg.uphill);
    for (int dry = 0; dry < static_cast<int>(cfg.patience) && update();) {
      int slack = e.uniform() < cfg.uphill_probability ? e.pick(uphill + 1) : 0;
      if (e.area() + slack > low + uphill) slack = 0;
      e.shrink(depth, slack);
      if (e.area() < low) {
        low = e.area();
        dry = 0;
        if (low < static_cast<int>(best.num_ands())) best = e.save();
      } else {
        ++dry;
      }
    }
    if (mark < 3 && e.area() == static_cast<int>(best.num_ands())) best = e.save();  // drift
  }
  if (!search::equivalent(best, start)) throw std::logic_error("wrong result");
  e.load(best);
  if (e.depth() > depth) throw std::logic_error("too deep");
  return best;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 7) return 2;
  const auto net = parse_aiger_file(argv[1]);
  if (!net) throw std::runtime_error("cannot read the circuit");
  const int depth = std::stoi(argv[2]), first = std::stoi(argv[6]);
  const auto seed = std::stoull(argv[3]);
  const double warm = std::stod(argv[4]), extra = std::stod(argv[5]);
  search::Settings single, joint;
  joint.joint = 0.5;
  for (int i = 7; i < argc; ++i) {
    const std::string item = argv[i];
    const auto at = item.find('=');
    joint.set(item.substr(0, at), std::stod(item.substr(at + 1)));
  }
  std::array<std::uint32_t, 3> marks{};
  Aig base;
  {
    search::Engine e(seed, *net, single);
    base = walk(e, *net, depth, single, warm, marks);
  }
  std::array<std::array<std::uint32_t, 3>, 2> result{};
  search::Counts counts;
  for (int turn = 0; turn < 2; ++turn) {
    const int arm = turn ^ first;
    const search::Settings& cfg = arm ? joint : single;
    search::Engine e(seed + 1000, *net, cfg);
    walk(e, base, depth, cfg, extra, result[arm]);
    if (arm) counts = e.counts();
  }
  std::cout << net->num_ands() << ' ' << base.num_ands();
  for (const auto& r : result)
    for (auto x : r) std::cout << ' ' << x;
  std::cout << " |";
  for (auto x : counts.joint) std::cout << ' ' << x;
  std::cout << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << "area-probe: " << e.what() << '\n';
  return 1;
}
