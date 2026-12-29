// In-memory resynthesis of small combinational AIGs (at most 20 inputs) on one CPU thread.
//
// Every gate keeps its complete truth table and a short sample of it. Replacements are looked
// for on the sample, including which sampled patterns are observable at an output. A candidate
// is then checked on all patterns, and only the changed part of its fanout is re-evaluated. A
// pattern that refutes a candidate joins the sample, so the same mistake is not repeated.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "aig/aig.hpp"
#include "search/remap.hpp"

namespace aig::search {

using Word = std::uint64_t;

inline constexpr std::uint32_t kMaxInputs = 20;
// Least and most words per sampled table. The sample doubles while many candidates fail on the
// complete tables and halves again when almost none do. Tables of functions with few patterns
// repeat them to fill kLeastSample words.
inline constexpr std::size_t kLeastSample = 16;
inline constexpr std::size_t kMostSample = 256;

// Search settings. `aig-search --set name=value` changes one; docs/architecture.md explains them.
struct Settings {
#define AIG_SEARCH_SETTINGS(X)                                                                   \
  X(divisors, 1024)          /* signals considered per gate */                                   \
  X(pair_factors, 64)        /* factors whose pairs are tried */                                 \
  X(outer_factors, 6)        /* outer literals of two-gate forms */                              \
  X(xor_checks, 16)          /* signature matches tried for an XOR */                            \
  X(selectors, 3)            /* selectors tried for a multiplexer */                             \
  X(enough, 24)              /* candidates after which enumeration stops */                      \
  X(checks, 6)               /* candidates checked on all patterns */                            \
  X(sample_grow, 0.2)        /* share of failed checks above which the sample doubles */         \
  X(sample_shrink, 0.02)     /* and below which it halves */                                     \
  X(balance_leaves, 24)      /* leaves of a rebalanced conjunction */                            \
  X(expand_levels, 8)        /* levels of a Shannon expansion */                                 \
  X(cut_leaves, 10)          /* leaves of a collapsed cut, at most 16 */                         \
  X(cubes, 40)               /* products of a collapsed cut */                                   \
  X(cut_checks, 12)          /* checks of a collapsed cut on all patterns */                     \
  X(depth_memory, 8)         /* depth steps before retrying a gate that failed */                \
  X(critical_samples, 3)     /* rebuildable gates compared per depth step */                     \
  X(kind_power, 1)           /* how strongly depth moves are tried by their yield; 0: always */  \
  X(kind_least, 0.1)         /* least probability of trying a kind of depth move */              \
  X(kind_memory, 300)        /* depth steps over which the yield is measured */                  \
  X(remap_probability, 0.2)  /* episodes that first rebuild the whole circuit for depth */       \
  X(remap_leaves, 6)         /* leaves per cut there, at most 6 */                               \
  X(remap_cuts, 8)           /* cuts kept per gate */                                            \
  X(rebuild, 0)              /* share of the work spent on passes over whole circuits */         \
  X(rebuild_steps, 4)        /* passes without progress before starting over */                 \
  X(rebuild_between, 0)      /* passes that aim at a depth between two of the front */           \
  X(opening, 0)              /* starts that first get passes over the whole circuit */          \
  X(opening_least, 0.0005)   /* share of the gates that a round of them must save */            \
  X(opening_dry, 60)         /* area steps without progress that end the opening */             \
  X(opening_flows, 0)        /* microseconds per gate for the fixed flows, one per thread */    \
  X(ladder, 0)               /* passes over whole circuits that serve several depths */         \
  X(ladder_points, 3)        /* ways to build a gate that they keep */                          \
  X(ladder_goals, 6)         /* depths per pass */                                              \
  X(ladder_kept, 3)          /* results per pass that are rewritten */                          \
  X(lag, 1)                  /* epochs before the threads know what the others found */         \
  X(rebuild_trees, 0)        /* mapping passes that also split functions into blocks */          \
  X(polish, 0)               /* share of the work spent on area steps only */                    \
  X(pause, 0)                /* 1: long episodes pause while rebuild or polish is behind */      \
  X(reach, 3)                /* start from circuits up to this many levels deeper */             \
  X(cleanup, 20)             /* area steps after each depth step */                              \
  X(patience, 600)           /* area steps without progress before restarting */                 \
  X(uphill, 2)               /* gates an area step may add */                                    \
  X(uphill_probability, 0.1) /* share of area steps that may add gates */                        \
  X(start_probability, 0.1)  /* episodes that restart from an input circuit */                   \
  X(dive_probability, 0.3)   /* episodes that reduce depth until stuck */                        \
  X(drift_probability, 1)    /* episodes that leave an equally large circuit to the next */      \
  X(exchange_low, 0.3)       /* gates worth one late gate, drawn from this range */              \
  X(exchange_high, 5)                                                                            \
  X(growth, 1.8)             /* area limit of a depth reduction, relative to the front */        \
  X(depth_bias, 2)           /* time per depth is proportional to depth ** -depth_bias */        \
  X(stride, 0.1)             /* largest share of the depth removed in one round */                \
  X(retries, 200)            /* times an episode goes on after no gate can be rebuilt earlier */  \
  X(retry_moves, 4)          /* most gates rebuilt at any cost before going on */                 \
  X(retry_walk, 200)         /* area steps before going on */
#define X(name, value) double name = value;
  AIG_SEARCH_SETTINGS(X)
#undef X
  // Throws std::invalid_argument for an unknown name or a value out of range.
  void set(std::string_view name, double value);
};

// Truth tables of one thread, reference counted. Row s has a complete and a sampled table.
class Tables {
 public:
  explicit Tables(std::size_t words) : words_(words) {}
  ~Tables();
  Tables(const Tables&) = delete;
  Tables& operator=(const Tables&) = delete;

  int get();
  void keep(int s) { ++refs_[s]; }
  void drop(int s) {
    if (--refs_[s] == 0) unused_.push_back(s);
  }
  Word* full(int s) const { return full_[s]; }  // never moves
  // Moves when get() adds rows.
  Word* sample(int s) { return samples_.get() + static_cast<std::size_t>(s) * stride_; }
  const Word* sample(int s) const {
    return samples_.get() + static_cast<std::size_t>(s) * stride_;
  }
  // Changes the size of all samples and clears them.
  void resize_samples(std::size_t words);
  std::size_t rows() const { return refs_.size(); }
  bool used(int s) const { return refs_[s] > 0; }

 private:
  struct Free {
    void operator()(Word* p) const { std::free(p); }
  };
  void reserve_samples(std::size_t rows);

  std::size_t words_, stride_ = kLeastSample;
  std::vector<void*> chunks_;
  std::vector<Word*> full_;
  std::unique_ptr<Word[], Free> samples_;
  std::size_t sample_rows_ = 0;  // room in samples_
  std::vector<int> refs_, unused_;
};

// Open-addressing hash map from 64-bit keys to node numbers.
class FlatMap {
 public:
  void clear();  // takes constant time
  // Value of a key, or -1.
  int find(Word key) const;
  void set(Word key, int value);  // adds or overwrites
  void erase(Word key, int value);  // only if the key has this value

 private:
  struct Entry {
    Word key = 0;
    int value = -1;
    unsigned era = 0;  // entries from before the last clear() are empty
  };
  bool holds(const Entry& e) const { return e.value >= 0 && e.era == era_; }
  std::size_t home(Word key) const {
    return static_cast<std::size_t>(key * 0x9e3779b97f4a7c15ull >> 20) & (entries_.size() - 1);
  }
  std::size_t slot(Word key) const;
  std::vector<Entry> entries_ = std::vector<Entry>(1 << 9);
  std::size_t used_ = 0;
  unsigned era_ = 0;
};

// A circuit that is edited in place. Node 0 is constant false, then come the inputs; gate
// numbers are arbitrary and stay the same while the gate lives. No two nodes have the same
// function up to complement, unless the deeper one was there first.
struct Graph {
  std::vector<int> a, b, level, refs, slot;  // by node; slot < 0 marks an unused number
  std::vector<Word> hash;                    // of the function up to complement
  std::vector<int> order, place;  // gates by level, and the position of each node there
  std::vector<int> outs, unused;
  FlatMap structures, functions;  // fanin pair or hash to node
  int nodes() const { return static_cast<int>(a.size()); }
  int area() const { return static_cast<int>(order.size()); }
  int depth() const;
};

// Up to three new gates. Operands are node literals, or fresh() literals of earlier new gates.
struct Move {
  int gates = 0;
  std::array<std::array<int, 2>, 3> arg{};
  int root = 0;
  int gain = 0;
  static constexpr int fresh(int t, int inv = 0) { return -1 - t - 4 * inv; }
};

struct Counts {
  std::uint64_t tried = 0, taken = 0, checked = 0, refuted = 0;
  std::array<std::uint64_t, 4> deepened{};  // balance, expand, resubstitute, collapse
};

class Engine {
 public:
  // Starts from `golden`; all later circuits must compute its function.
  Engine(std::uint64_t seed, const Aig& golden, const Settings& settings);
  // Without a circuit until load(). `functions` holds the complete tables of all outputs.
  Engine(std::uint64_t seed, std::uint32_t inputs,
         std::shared_ptr<const std::vector<Word>> functions, const Settings& settings);

  void prepare();  // computes the tables of the inputs; load() does it if nobody did
  void load(const Aig& net);
  Aig save() const;
  bool correct() const;  // compares all patterns of all outputs
  // Whether levels, use counts, places, tables and samples match the gates. For tests; slow.
  bool consistent() const;
  int area() const { return g_.area(); }
  int depth() const { return g_.depth(); }

  // Replaces one random gate, within the depth limit, with zero to three gates over existing
  // signals. The area grows by at most `slack`. Equal-size changes are kept.
  bool shrink(int depth, int slack);
  // Makes some gates on paths longer than `goal` shallower. `exchange` is the area worth one
  // gate that is no longer late.
  bool deepen(int goal, double exchange);

  // Rebuilds random gates regardless of depth and area, to get away from a dead end.
  void shake(int moves);

  // Rebuilds the whole circuit for about `goal` levels, or as few as its cuts allow.
  void remap(int goal);

  double uniform() { return static_cast<double>(rng_() >> 11) * 0x1p-53; }
  int pick(int n) { return static_cast<int>(rng_() % static_cast<unsigned>(n)); }
  // Deterministic clock: an estimate of the nanoseconds spent, from the work done.
  std::uint64_t clock() const { return clock_; }
  void advance(std::uint64_t ns) { clock_ += ns; }
  const Counts& counts() const { return counts_; }

 private:
  struct Factor {
    int lit, row;  // row of the packed table, if any
  };
  struct Cube {
    unsigned pos, neg;
  };
  using Sample = std::array<Word, kMostSample>;
  // Up to 128 observable patterns with value 1 and as many with value 0, side by side.
  using Pack = std::array<Word, 4>;

  const Word* full(int node) const { return tables_.full(g_.slot[node]); }
  const Word* sample(int node) const { return tables_.sample(g_.slot[node]); }

  // Editing (see engine.cpp).
  void release(Graph& g);
  void copy(const Graph& from, Graph& to);
  int new_node(int a, int b, int level, int slot, Word hash);
  int same_function(const Word* table, Word hash) const;
  int land(int x, int y);
  int tree(std::vector<int>& lits);
  int build(const Move& m);
  void mark_cone(int k);
  void forward(int j, int lit);
  void update(int j);
  void kill_unused();
  void substitute(int k, int lit);
  void sort_gates();

  void analyse(int depth);
  int freed(int k, const int* keep, int count);
  void observe(int k);
  template <class F>
  bool check(int k, F value);
  bool check(int k, const Move& m);
  void learn(std::size_t word, Word wrong);
  void take_sample(std::size_t words);
  void adapt_sample();

  void classify(int level);
  template <class F>
  void pairs(std::vector<Factor>& list, bool conjunction, F found);
  bool fits(int k, const Move& m) const;
  void offer(Move m, int k, int floor);
  bool settle_candidates(int k);
  bool resub(int k, int limit, int floor);
  void pack(int limit);
  Pack packed(int node) const;
  void classify_packed(const Pack& need);
  template <class F>
  void packed_pairs(std::vector<Factor>& list, const Pack& need, bool conjunction, F found);
  void two_gates(int k, int limit, int floor);
  void exclusive(int k, int floor);
  void multiplex(int k, int floor);

  bool balance(int k);
  bool expand(int k);
  bool collapse(int k);
  void patterns(const std::vector<int>& cut, std::vector<Word>& on, std::vector<Word>& off);
  int late(int goal);
  bool deepen_at(int k, int kind);
  std::array<double, 4> kind_chances() const;

  Settings cfg_;
  int inputs_, outputs_;
  std::size_t words_;
  std::size_t sampled_words_ = kLeastSample;
  bool prepared_ = false;
  Tables tables_;
  std::mt19937_64 rng_;
  Remapper remapper_;
  Graph g_, base_, chosen_, empty_;
  std::vector<Word> input_hash_;
  std::shared_ptr<const std::vector<Word>> spec_;
  std::vector<std::uint32_t> sampled_;  // pattern behind each sample bit
  std::size_t next_sample_ = 0;
  int judged_ = 0, failed_checks_ = 0;  // since the sample size was last reviewed
  std::uint64_t clock_ = 0;
  Counts counts_;

  // Editing.
  std::vector<int> moved_;             // literal that replaces a node, or -1
  std::vector<unsigned char> marks_;   // why the users of a node need an update
  std::vector<int> fresh_, dead_, count_;
  std::vector<char> keep_out_;  // nodes that new gates must not merge with

  // Of the current circuit.
  bool analysed_ = false;
  bool loose_ = false;  // depth moves may leave a gate as deep as before, or deeper
  int target_ = 0;
  std::vector<int> required_;
  // Of the observed gate.
  struct Step {
    int node, x, y;  // operands: position in the cone, or -1 when unaffected
    int a, b;
  };
  std::vector<Step> cone_;
  std::vector<int> cone_at_, ends_;
  struct Rows {
    unsigned start, changed;  // of flipped_, and which stretches of the sample are there
  };
  std::vector<Rows> rows_at_;  // by position in the cone
  std::vector<int> reach_;  // last position in the cone that uses this one
  std::vector<char> changed_;
  std::vector<Word> flipped_;
  Sample on_{}, off_{}, care_{};
  std::array<Word, 32> wrong_{};
  std::size_t wrong_from_ = 0;
  std::size_t last_block_ = 0;
  // Candidate search.
  std::vector<int> pool_, touched_, gone_, stack_;
  struct Open {
    int node;
    std::uint8_t seen;  // combinations of the value of the gate and of the node
  };
  std::vector<Open> open_;
  std::vector<Factor> up_, down_, up2_, down2_;
  std::vector<int> equal_;  // literals
  std::vector<Word> rows_;
  struct Pick {
    int word, shift;  // sample word, first bit in the word of the pack
    Word mask;
  };
  std::array<std::vector<Pick>, 4> picks_;  // by word of the pack: two for on-, two for off-
  std::array<std::vector<Word>, 4> packs_;  // by word of the pack and position in packed_pool_
  std::vector<int> packed_pool_;
  Pack packed_care_{};
  std::vector<Word> signatures_;
  std::array<Word, 512> seen_signatures_{};  // hashes of signatures, one bit each
  std::vector<Move> found_;
  Move best_;
  // Depth moves.
  std::vector<int> leaves_, levels_, products_, cut_, next_, nodes_, cofactor_;
  std::vector<char> seen_;
  std::vector<Word> arena_, cut_on_, cut_off_, upper_, cover_;
  std::vector<Cube> cubes_, best_cubes_;
  std::array<std::vector<char>, 4> pattern_marks_;
  std::unordered_map<Word, long> failed_;
  long depth_steps_ = 0;
  std::vector<std::pair<int, unsigned>> skipped_;  // gates and the kinds not tried there
  // By kind of depth move: recent work, and how often its result was the best of a step.
  std::array<double, 4> kind_work_{}, kind_wins_{};
};

// Words of a complete truth table.
std::size_t table_words(std::uint32_t inputs);

}  // namespace aig::search
