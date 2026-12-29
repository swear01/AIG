#include <aig/flow.hpp>

AIG_FLOW(polish) {
  auto w = flow.worker(flow.seed);
  for (auto c : flow.starts()) {
    auto next = w.run(c, "resyn2rs");
    flow.keep(next);
    w.load(next);
    for (int i = 0; i < 100 && flow.running(); ++i) w.shrink(next.depth());
    flow.keep(w.save());
  }
}
