// Rebuilds a whole circuit for depth: every gate it needs becomes a balanced sum of products over
// a cut of at most six signals, chosen by arrival time, and by area where there is time left.
#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <unordered_map>
#include <vector>

#include "aig/aig.hpp"

namespace aig::search {

class Remapper {
 public:
  // Gates are kept in a new circuit of about `depth` levels, or as few as the cuts allow.
  // `work` grows by an estimate of the nanoseconds spent.
  Aig run(const Aig& net, int depth, int leaves, int cuts, std::mt19937_64& rng,
          std::uint64_t& work);

 private:
  static constexpr int kLeaves = 6;
  struct Cube {
    unsigned pos, neg;
  };
  struct Form {  // covers of a function and of its complement
    std::array<std::vector<Cube>, 2> cubes;
    std::array<int, 2> gates{};
  };
  struct Cut {
    std::uint64_t table = 0;  // repeated to six variables
    std::uint64_t signature = 0;
    std::array<int, kLeaves> leaf{};
    int size = 0, phase = 0, arrival = 0;
    double area = 0;
  };

  const Form& form(std::uint64_t table);
  // Conjunction of two cuts, if it has few enough leaves.
  bool merge(const Cut& x, const Cut& y, int leaves, Cut& to) const;
  void rate(Cut& cut);

  std::unordered_map<std::uint64_t, Form> forms_;
  std::vector<std::vector<Cut>> cuts_;
  std::vector<Cut> found_;
  std::vector<int> arrival_, required_, users_, levels_, products_;
  std::vector<double> flow_;
};

}  // namespace aig::search
