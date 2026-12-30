#pragma once
#include "internal.hpp"
#include "run/summary.hpp"

namespace aig::run {
// An exact test only for small graphs. A wide match must still be proved.
bool screen(const Aig& ref, const Aig& other, uint64_t seed);

// Diagnostic only, after a failed starting-circuit check.
std::string explain_difference(const Aig& ref, const Aig& other, uint64_t seed);

// Keep wide candidates separate until SAT has checked each one against the
// raw reference. In particular a cheap unproved graph must never prune a
// more expensive but provable one, even provisionally.
class ProofQueue {
 public:
  void add(const Aig& net, uint64_t cap);
  void commit() { committed_ = graphs_.size(); }
  void prove(const Options&, const Aig&, search::Front&, Summary&, const fs::path& scratch) const;

 private:
  uint64_t used_ = 0;
  size_t committed_ = 0;
  std::vector<Aig> graphs_;
};
}  // namespace aig::run
