// Rewrites a whole circuit for area: every gate may be replaced by a library structure over a
// cut of four signals when that saves gates, counting those that exist already.
#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "aig/aig.hpp"

namespace aig::search {

class Rewriter {
 public:
  struct Options {
    int cuts = 8;           // kept per gate
    int leaves = 4;         // more: one reconvergent cut of this size, as a factored form
    int least = 1;          // gates that a replacement must save; 0 also takes equal ones
    bool keep_depth = true; // no output gets later than `depth`
  };
  Aig run(const Aig& net, int depth, const Options& options, std::mt19937_64& rng,
          std::uint64_t& work);

 private:
  struct Cut {
    std::array<int, 4> leaf{};
    std::uint16_t table = 0;
    std::uint8_t size = 0;
    std::uint32_t signature = 0;
  };
  int resolve(int lit) const;
  int find(int x, int y) const;  // gate with these operands, or -1
  void put(int k);
  void take_out(int k);
  int gate(int x, int y);  // literal of a conjunction
  int release(int k);      // gates that disappear without gate k
  void restore(int k);
  void remove(int k);
  void enumerate(int k, int limit);
  bool rewrite(int k, const Options& options, std::mt19937_64& rng);
  bool refactor(int k, const Options& options, std::mt19937_64& rng);
  bool replace(int k, int lit);
  // A structure that is not built, only priced. Its new gates get numbers from kNew.
  static constexpr int kNew = 1 << 28;
  int level(int lit) const {
    return lit >> 1 >= kNew ? trial_levels_[static_cast<std::size_t>((lit >> 1) - kNew)]
                            : level_[lit >> 1];
  }
  int try_gate(int x, int y);

  int trial_root_ = 0, trial_cost_ = 0, trial_limit_ = 0;
  bool trial_failed_ = false;
  std::vector<int> trial_levels_;
  std::vector<int> cut_, cone_, where_;
  std::vector<std::uint64_t> words_;

  std::vector<int> a_, b_, level_, refs_, required_, moved_, table_;
  std::size_t taken_ = 0;  // slots of table_ that are not empty
  std::vector<std::uint8_t> state_;  // 0 not reached, 1 done, 2 gone
  std::vector<std::uint32_t> mark_;
  std::uint32_t stamp_ = 0;
  std::vector<Cut> cuts_;
  std::vector<std::uint8_t> kept_;
  std::vector<int> stack_;
  std::vector<Cut> found_;
  int stride_ = 0, inputs_ = 0;
  std::uint64_t steps_ = 0;
};

}  // namespace aig::search
