// Flip an output for the initial sweep and for the first improving pass. The
// driver must keep searching without publishing either invalid result.
#undef computes
#include <algorithm>
#include "search/search.hpp"
#include "search/sweep.hpp"

namespace aig::search {
int checks = 0;

bool check_with_fault(const Aig& net, const std::vector<Word>& tables, std::uint64_t& work) {
  ++checks;
  if (checks != 1 && checks != 3) return computes(net, tables, work);
  Aig bad = net;
  bad.pos.at(0) ^= 1;
  return computes(bad, tables, work);
}
}  // namespace aig::search

int main() {
  using namespace aig;
  Aig chain = Aig::with_inputs(10);
  Lit x = chain.pi_lit(0);
  for (unsigned i = 1; i < chain.num_pis; ++i)
    x = chain.add_and(std::min(x, chain.pi_lit(i)), std::max(x, chain.pi_lit(i)));
  chain.add_po(x);
  search::Options options;
  options.epochs = 2;
  options.epoch_ms = 10;
  options.settings.opening = 1;
  search::Report report;
  const auto front = search::search({chain}, options, &report);
  if (report.rejected_passes != 2 || report.epochs != 2 || front.empty()) return 1;
  for (const auto& [depth, net] : front)
    if (!search::equivalent(net, chain)) return 1;
  return 0;
}
