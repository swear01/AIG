// Rebuilds a whole circuit for depth, for circuits of any size. Every gate that is needed becomes
// a balanced sum of products over a cut of at most six signals. A first pass finds the earliest
// arrival of every gate; later passes choose smaller cuts wherever there is time left.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>

#include "aig/aig.hpp"
#include "cpu/stop.hpp"

namespace aig::cpu {

class Team;

class Mapper {
 public:
  // Optional per-call flow policy. Search and multi-goal mapping stay serial.
  // min_work is expressed in eligible roots at six leaves and eight cuts.
  struct Parallel {
    Team& team;
    unsigned min_width, min_work, chunk;
    bool used = false;
  };
  struct Options {
    int leaves = 6;        // per cut, at most 6
    int cuts = 8;          // kept per gate
    int flow_passes = 1;   // passes that choose cuts by their share of the area below
    int exact_passes = 2;  // passes that choose cuts by the gates they add to the current choice
    double noise = 0;      // random share added to the areas, for different results
    bool trees = false;    // also build functions from blocks that share no signals
    Stop stop{};
  };
  // The result has about `depth` levels, or as few as the cuts allow. `work` grows by an
  // estimate of the nanoseconds spent.
  Aig run(const Aig& net, int depth, const Options& options, std::mt19937_64& rng,
          std::uint64_t& work, Parallel* plan = nullptr);
  // One circuit per goal, from one enumeration of the cuts: every gate keeps up to `points`
  // ways to build it that trade arrival against area, and each goal picks among them. Passes on
  // each result as soon as it is there, until `take` returns false.
  void run(const Aig& net, const std::vector<int>& goals, int points, const Options& options,
           std::mt19937_64& rng, std::uint64_t& work, const std::function<bool(Aig)>& take);

 private:
  static constexpr int kLeaves = 6;
  using Table = std::uint64_t;
  struct Cube {
    std::uint8_t pos, neg;
  };
  // Covers of a function and of its complement, in cubes_.
  struct Form {
    std::array<std::uint32_t, 2> first{};
    std::array<std::uint8_t, 2> count{};
    std::array<std::uint8_t, 3> gates{0, 0, 255};  // the last one is for the tree
    // The tree: steps over the leaves (0-5) and earlier steps (6 and up), and its root literal.
    std::uint32_t steps = 0;
    std::uint8_t step_count = 0, root = 0;
    bool split = false;  // the tree was looked for
  };
  // A conjunction or parity of literals 2 * signal + inverted.
  struct Step {
    std::uint32_t first;
    std::uint8_t count;
    bool parity;
  };
  struct Cut {
    Table table = 0;  // repeated to six variables
    Table signature = 0;
    std::array<int, kLeaves> leaf{};
    std::uint32_t form = 0;
    float area = 0;
    std::uint8_t size = 0, phase = 0;
    std::int16_t arrival = 0;
  };

  // A way to build a gate, when each leaf arrives as given.
  struct Point {
    Cut cut;  // with its phase, arrival and area
    std::array<std::int16_t, kLeaves> leaf_arrival{};
    float flow = 0;  // area shared among the users
  };

  void prepare(const Aig& net, const Options& options);
  void enumerate(const Aig& net, std::size_t points, const Options& options, std::mt19937_64& rng,
                 std::uint64_t& work);
  void select(const Aig& net, int depth);
  void refine(const Aig& net, std::uint64_t& work);
  int arrival(const Cut& cut) const;
  std::uint32_t form(Table table);
  void decompose(Table table, Form& f);
  using Places = std::array<std::array<std::uint8_t, kLeaves + 1>, 2>;
  static bool join(const Cut& x, const Cut& y, int leaves, Cut& to, Places& at);
  static Table conjunction(const Cut& x, const Cut& y, unsigned inverted, const Places& at);
  // For each set of the first and of the last three leaves, the sum of 2^arrival above a base.
  struct Weights {
    std::array<std::array<std::uint64_t, 8>, 2> sums;
    int base;
  };
  Weights weigh(const Cut& cut) const;
  int cover_arrival(const Weights& w, const Form& f, int phase) const;
  int phase_arrival(const Cut& cut, const Form& f, int phase) const;
  int tree_arrival(const Cut& cut, const Form& f) const;
  // Earliest way to build a cut, or the smallest one that is early enough. Phase 0 and 1 are the
  // covers of the function and of its complement, phase 2 is the tree.
  void rate(Cut& cut, int required, const Mapper& cache) const;
  void rate(Cut& cut, int required) const { rate(cut, required, *this); }
  double flow(const Cut& cut, const Mapper& cache) const;
  int hold(const Cut& cut);  // gates that this cut adds to the choice
  int drop(const Cut& cut);  // and that disappear with it
  struct Batch;
  void pass(const Aig& net, const Options& options, int kind, std::mt19937_64& rng,
            std::uint64_t& work, Batch* batch);
  std::array<int, kLeaves> spans(const Cut& cut) const;
  void require(const Aig& net, int depth);
  Aig build(const Aig& net) const;

  std::vector<Cube> cubes_;
  std::vector<Step> steps_;
  std::vector<std::uint8_t> literals_;
  bool trees_ = false;
  std::vector<Form> forms_;
  std::vector<Table> keys_;            // open-addressing map from tables to forms
  std::vector<std::uint32_t> values_;  // number of the form plus one
  std::vector<Cut> cuts_;              // a fixed number of places per node
  std::vector<std::uint8_t> kept_;     // places in use
  std::vector<Cut> best_, found_;
  std::vector<Point> points_;           // a fixed number of places per node, earliest first
  std::vector<std::uint8_t> pointed_;   // places in use
  std::size_t point_stride_ = 0;
  std::vector<int> arrival_, required_, refs_, stack_;
  std::vector<float> flow_, users_;
  std::size_t stride_ = 0;
};

}  // namespace aig::cpu
