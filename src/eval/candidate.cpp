#include "eval/candidate.hpp"

namespace aig {

// Interface stub so downstream modules can link; the evaluator follows.
void evaluate(const Aig&, const Analysis&, const CutSet&, std::uint32_t,
              std::vector<Candidate>& out, EvalStats& st) {
  out.clear();
  st = EvalStats{};
}

}  // namespace aig
