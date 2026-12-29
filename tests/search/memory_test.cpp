#include "search/memory.hpp"
#include "run/resources.hpp"

#include <array>
#include <stdexcept>

int main() {
  using namespace aig;
  constexpr std::uint64_t gib = 1ULL << 30;
  const run::Resources limit{16, 4 * gib};
  std::array starts{Aig::with_inputs(20)};
  auto& g = starts[0];
  Lit x = g.pi_lit(0);
  for (unsigned i = 0; i < 1600; ++i) x = g.add_and(x, g.pi_lit(i % 20));
  g.add_po(x);
  const auto large = search::estimate_memory(starts);
  const auto fit = limit.workers(16, large.shared, large.per_worker);
  if (!fit || fit >= 16 || large.per_worker < 1600 * (1ULL << 17)) return 1;
  if (run::Resources{1, 1}.workers(1, large.shared, large.per_worker)) return 2;
  const run::Resources tight{16, 7 * gib / 2};
  if (tight.memory_workers(large.shared, large.per_worker) >= 16) return 7;
  // Representative multi-start screen: a wide, shallow graph and two
  // smaller starts for the same 16-input, 16-output problem.
  std::array shapes{Aig::with_inputs(16), Aig::with_inputs(16), Aig::with_inputs(16)};
  unsigned sizes[] = {2216, 26569, 2072};
  for (unsigned j = 0; j < shapes.size(); ++j) {
    auto& graph = shapes[j];
    auto y = graph.pi_lit(0);
    for (unsigned i = 0; i < sizes[j]; ++i) y = graph.add_and(y, graph.pi_lit(i % 16));
    for (int i = 0; i < 16; ++i) graph.add_po(y);
  }
  search::Settings screen;
  screen.growth = 1.8;
  const auto normal = search::estimate_memory(shapes, screen);
  if (limit.workers(4, normal.shared, normal.per_worker) != 4) return 8;
  search::Settings cfg;
  cfg.growth = 3;
  if (search::estimate_memory(starts, cfg).per_worker <= large.per_worker) return 3;
  std::array small{Aig::with_inputs(2)};
  if (search::estimate_memory(small).per_worker >= large.per_worker) return 4;
  std::array mixed{Aig::with_inputs(20), g};
  mixed[0].add_po(0);
  const auto many = search::estimate_memory(mixed);
  if (many.per_worker < large.per_worker || many.shared <= large.shared) return 5;
  try {
    std::array bad{Aig::with_inputs(21)};
    search::estimate_memory(bad);
    return 6;
  } catch (const std::invalid_argument&) {}
}
