#include <aig/flow.hpp>

AIG_FLOW(explore) {
  auto w = flow.worker(flow.seed);
  auto c = flow.starts().at(0);
  for (unsigned i = 0; i < flow.epochs && flow.running(); ++i) {
    auto branch = w.run(c, "restructure --noise 0.25; balance");
    flow.keep(branch);
    w.load(branch);
    w.shake(2);
    if (branch.depth()) w.deepen(branch.depth() - 1);
    for (int j = 0; j < 50; ++j) w.shrink(branch.depth());
    c = w.run(w.save(), "rewrite -z; balance");
    flow.keep(c);
    flow.epoch();  // Both submissions count, or neither does.
  }
}
