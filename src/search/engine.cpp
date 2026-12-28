#include "search/engine.hpp"

#include <sys/mman.h>
#ifdef __BMI2__
#include <immintrin.h>
#endif

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>

#include "sop.hpp"

namespace aig::search {
namespace {

using Ints = std::vector<int>;

constexpr std::size_t kBlock = 32;  // words re-evaluated at a time on complete tables

Word sign(int lit) { return Word{0} - static_cast<Word>(lit & 1); }
int random_bit(Word x, std::mt19937_64& rng) {
  for (int skip = static_cast<int>(rng() % static_cast<unsigned>(std::popcount(x))); skip; --skip)
    x &= x - 1;
  return std::countr_zero(x);
}

Word digest(const Word* t, std::size_t words) {
  constexpr std::size_t kLanes = 16;
  static_assert(kLeastSample % kLanes == 0);
  const Word flip = Word{0} - (t[0] & 1);
  std::array<Word, kLanes> lane;
  for (std::size_t i = 0; i < kLanes; ++i) lane[i] = (i + 1) * 0xc2b2ae3d27d4eb4full;
  // Multiply with carry: each step is one-to-one in the word and in the state.
  // Four stretches of the table are enough: equal hashes are compared in full.
  for (std::size_t w = 0; w < words; w += std::max(kLanes, words / 4))
    for (std::size_t i = 0; i < kLanes; ++i) {
      const Word v = lane[i] ^ t[w + i] ^ flip;
      lane[i] = (v & 0xffffffffull) * 0xfe5cd6a5ull + (v >> 32);
    }
  Word x = 0x9e3779b97f4a7c15ull;
  for (Word v : lane) {
    x = (x ^ v) * 0xff51afd7ed558ccdull;
    x ^= x >> 32;
  }
  return x;
}

bool same_table(const Word* p, const Word* q, Word flip, std::size_t words) {
  for (std::size_t from = 0; from < words; from += kLeastSample) {
    Word diff = 0;
    for (std::size_t w = from; w < from + kLeastSample; ++w) diff |= p[w] ^ flip ^ q[w];
    if (diff) return false;
  }
  return true;
}

}  // namespace

std::size_t table_words(std::uint32_t inputs) {
  return std::max(kLeastSample, inputs > 6 ? std::size_t{1} << (inputs - 6) : 1);
}

void Settings::set(std::string_view name, double value) {
  Settings next = *this;  // a rejected value changes nothing
  double* found = nullptr;
#define X(field, unused) \
  if (name == #field) found = &next.field;
  AIG_SEARCH_SETTINGS(X)
#undef X
  if (!found) throw std::invalid_argument("unknown setting " + std::string(name));
  if (!std::isfinite(value) || value < 0 || value > 1e9)
    throw std::invalid_argument("setting out of range: " + std::string(name));
  *found = value;
  if (next.cut_leaves < 3 || next.cut_leaves > 16 || next.pair_factors < 2 ||
      next.exchange_low <= 0 || next.exchange_high < next.exchange_low || next.growth < 1 ||
      next.kind_memory < 1 || next.frontier <= 0 || next.remap_leaves < 2 || next.remap_cuts < 1 ||
      (next.below_growth > 0 && next.below_growth < 1) || next.charge_running > 1 || next.refactor > 1 || next.late_paths > 1)
    throw std::invalid_argument("setting out of range: " + std::string(name));
  *this = next;
}

// ---- tables ----------------------------------------------------------------------------------

Tables::~Tables() {
  for (void* p : chunks_) std::free(p);
}

int Tables::get() {
  if (unused_.empty()) {
    // Tables a power of two apart would put the same word of every table into one cache set.
    constexpr std::size_t kChunk = std::size_t{1} << 21;
    const std::size_t row = (words_ + 24) * sizeof(Word);
    const std::size_t count = std::max<std::size_t>(1, kChunk / row);
    const std::size_t total = (count * row + kChunk - 1) / kChunk * kChunk;
    auto* p = static_cast<char*>(std::aligned_alloc(kChunk, total));
    if (!p) throw std::bad_alloc();
    madvise(p, total, MADV_HUGEPAGE);  // a hint; plain pages also work
    chunks_.push_back(p);
    for (std::size_t i = 0; i < count; ++i) {
      full_.push_back(reinterpret_cast<Word*>(p + i * row));
      refs_.push_back(0);
    }
    samples_.resize(refs_.size() * stride_);
    for (std::size_t i = 0; i < count; ++i)
      unused_.push_back(static_cast<int>(refs_.size() - 1 - i));
  }
  const int s = unused_.back();
  unused_.pop_back();
  refs_[s] = 1;
  return s;
}

void FlatMap::clear() {
  std::fill(entries_.begin(), entries_.end(), Entry{});
  used_ = 0;
}

std::size_t FlatMap::slot(Word key) const {
  std::size_t i = home(key);
  while (entries_[i].value >= 0 && entries_[i].key != key) i = (i + 1) & (entries_.size() - 1);
  return i;
}

int FlatMap::find(Word key) const { return entries_[slot(key)].value; }

void FlatMap::set(Word key, int value) {
  std::size_t i = slot(key);
  if (entries_[i].value < 0 && 2 * ++used_ >= entries_.size()) {
    std::vector<Entry> old(2 * entries_.size());
    std::swap(old, entries_);
    for (const Entry& e : old)
      if (e.value >= 0) entries_[slot(e.key)] = e;
    i = slot(key);
  }
  entries_[i] = {key, value};
}

void FlatMap::erase(Word key, int value) {
  std::size_t hole = slot(key);
  if (entries_[hole].value != value) return;
  --used_;
  // Close the gap so that every key stays reachable from its home.
  const std::size_t mask = entries_.size() - 1;
  for (std::size_t i = (hole + 1) & mask; entries_[i].value >= 0; i = (i + 1) & mask)
    if (((i - home(entries_[i].key)) & mask) >= ((i - hole) & mask)) {
      entries_[hole] = entries_[i];
      hole = i;
    }
  entries_[hole].value = -1;
}

int Graph::depth() const {
  int d = 0;
  for (int x : outs) d = std::max(d, level[x >> 1]);
  return d;
}

// ---- editing ---------------------------------------------------------------------------------
//
// A replacement first lands its new gates and then substitutes the old gate. substitute() walks
// the later gates in level order. A gate is updated only when an operand was replaced or got
// another function or level. An update may find that the gate has become equal to another one:
//
// - If that one is not after this gate in the order, its function is final and this gate is
//   replaced by it, provided that it is not deeper.
// - Otherwise this gate takes over the table entry, and the later one checks it when its turn
//   comes. It is marked kTwin so that it does.

namespace {
enum : unsigned char { kMoved = 1, kFunction = 2, kLevel = 4, kTwin = 8 };
constexpr unsigned char kAffectsUsers = kMoved | kFunction | kLevel;
Word fanin_key(int x, int y) {
  return static_cast<Word>(std::max(x, y)) << 32 | static_cast<unsigned>(std::min(x, y));
}
// Value of the conjunction if it needs no gate, or -1.
int trivial(int x, int y) {
  if (x < y) std::swap(x, y);
  if (y == 0 || x == (y ^ 1)) return 0;
  return y == 1 || x == y ? x : -1;
}
}  // namespace

void Engine::release(Graph& g) {
  for (int s : g.slot)
    if (s >= 0) tables_.drop(s);
  g.slot.clear();
}

void Engine::copy(const Graph& from, Graph& to) {
  release(to);
  to = from;
  for (int s : to.slot)
    if (s >= 0) tables_.keep(s);
  advance(300 + 5 * static_cast<std::uint64_t>(from.nodes()));
}

// Takes over the reference to the table.
int Engine::new_node(int a, int b, int level, int slot, Word hash) {
  int k;
  if (g_.unused.empty()) {
    k = g_.nodes();
    for (auto* v : {&g_.a, &g_.b, &g_.level, &g_.refs, &g_.slot, &g_.place}) v->push_back(0);
    g_.hash.push_back(0);
  } else {
    k = g_.unused.back();
    g_.unused.pop_back();
  }
  g_.a[k] = a;
  g_.b[k] = b;
  g_.level[k] = level;
  g_.refs[k] = 0;
  g_.slot[k] = slot;
  g_.place[k] = -1;
  g_.hash[k] = hash;
  const auto n = static_cast<std::size_t>(g_.nodes());
  if (marks_.size() < n) {
    marks_.resize(n, 0);
    moved_.resize(n, -1);
  }
  if (keep_out_.size() < n) keep_out_.resize(n, 0);
  keep_out_[k] = 0;
  if (joining_) {
    if (era_.size() < n) era_.resize(n, 0);
    era_[k] = 2;
  }
  return k;
}

// Literal of a node with this function, or -1.
int Engine::same_function(const Word* table, Word hash) const {
  const int m = g_.functions.find(hash);
  if (m < 0) return -1;
  const Word* other = full(m);
  const Word flip = Word{0} - ((table[0] ^ other[0]) & 1);
  return same_table(table, other, flip, words_) ? 2 * m + (flip != 0) : -1;
}

// Literal of a conjunction: an existing node, or a new gate without users.
int Engine::land(int x, int y) {
  if (const int t = trivial(x, y); t >= 0) return t;
  const Word key = fanin_key(x, y);
  const int twin = g_.structures.find(key);
  if (twin >= 0 && !keep_out_[twin]) return 2 * twin;
  const int slot = tables_.get();
  const Word fx = sign(x), fy = sign(y);
  const auto evaluate = [&](Word* t, const Word* p, const Word* q, std::size_t words) {
    for (std::size_t w = 0; w < words; ++w) t[w] = (p[w] ^ fx) & (q[w] ^ fy);
  };
  evaluate(tables_.full(slot), full(x >> 1), full(y >> 1), words_);
  evaluate(tables_.sample(slot), sample(x >> 1), sample(y >> 1), sampled_words_);
  const Word hash = digest(tables_.full(slot), words_);
  advance(60 + words_ / 6);
  const int level = 1 + std::max(g_.level[x >> 1], g_.level[y >> 1]);
  const int same = same_function(tables_.full(slot), hash);
  if (same >= 0 && !keep_out_[same >> 1] && g_.level[same >> 1] <= level) {
    tables_.drop(slot);
    return same;
  }
  const int k = new_node(x, y, level, slot, hash);
  ++g_.refs[x >> 1];
  ++g_.refs[y >> 1];
  if (twin >= 0) marks_[twin] |= kTwin;
  if (same >= 0) marks_[same >> 1] |= kTwin;
  g_.structures.set(key, k);
  g_.functions.set(hash, k);
  fresh_.push_back(k);
  return 2 * k;
}

// Conjunction of literals, joining the earliest two first. Uses up the list.
int Engine::tree(Ints& lits) {
  if (lits.empty()) return 1;
  const auto take = [&] {
    std::size_t best = 0;
    for (std::size_t i = 1; i < lits.size(); ++i)
      if (g_.level[lits[i] >> 1] < g_.level[lits[best] >> 1]) best = i;
    const int x = lits[best];
    lits[best] = lits.back();
    lits.pop_back();
    return x;
  };
  while (lits.size() > 1) {
    const int x = take(), y = take();
    lits.push_back(land(x, y));
  }
  return lits[0];
}

int Engine::build(const Move& m) {
  std::array<int, 3> made{};
  const auto operand = [&](int x) {
    if (x >= 0) return x;
    const int t = -1 - x;
    return made[t & 3] ^ (t >> 2);
  };
  for (int i = 0; i < m.gates; ++i) made[i] = land(operand(m.arg[i][0]), operand(m.arg[i][1]));
  return operand(m.root);
}

// Keeps new gates from merging with k or its fanout, which may change or close a cycle.
void Engine::mark_cone(int k) {
  keep_out_.assign(static_cast<std::size_t>(g_.nodes()), 0);
  keep_out_[k] = 1;
  for (std::size_t i = static_cast<std::size_t>(g_.place[k]) + 1; i < g_.order.size(); ++i) {
    const int j = g_.order[i];
    keep_out_[j] = keep_out_[g_.a[j] >> 1] | keep_out_[g_.b[j] >> 1];
  }
}

// From now on the users of gate j use a literal instead.
void Engine::forward(int j, int lit) {
  moved_[j] = lit;
  marks_[j] |= kMoved;
  g_.structures.erase(fanin_key(g_.a[j], g_.b[j]), j);
  g_.functions.erase(g_.hash[j], j);
  // Uses of the target are counted as the users arrive; keep it until then.
}

void Engine::update(int j) {
  const auto final_before = [&](int m) { return g_.place[m] < g_.place[j]; };
  const unsigned char why =
      static_cast<unsigned char>(marks_[g_.a[j] >> 1] | marks_[g_.b[j] >> 1]);
  if (why & kMoved) {
    g_.structures.erase(fanin_key(g_.a[j], g_.b[j]), j);
    for (int* side : {&g_.a[j], &g_.b[j]}) {
      const int old = *side >> 1;
      if (moved_[old] < 0) continue;
      *side = moved_[old] ^ (*side & 1);
      ++g_.refs[*side >> 1];
      if (--g_.refs[old] == 0) dead_.push_back(old);
    }
    if (const int t = trivial(g_.a[j], g_.b[j]); t >= 0) return forward(j, t);
  }
  const int x = g_.a[j], y = g_.b[j];
  if ((why & kMoved) || (marks_[j] & kTwin)) {
    const Word key = fanin_key(x, y);
    const int twin = g_.structures.find(key);
    if (twin >= 0 && twin != j) {
      if (final_before(twin)) return forward(j, 2 * twin);
      marks_[twin] |= kTwin;
    }
    g_.structures.set(key, j);
  }
  const int level = 1 + std::max(g_.level[x >> 1], g_.level[y >> 1]);
  if (level != g_.level[j]) {
    g_.level[j] = level;
    marks_[j] |= kLevel;
  }
  if (why & (kMoved | kFunction)) {
    const int slot = tables_.get();
    Word* t = tables_.full(slot);
    const Word *p = full(x >> 1), *q = full(y >> 1), *old = full(j);
    const Word fx = sign(x), fy = sign(y);
    Word diff = 0;
    for (std::size_t w = 0; w < words_; ++w) {
      t[w] = (p[w] ^ fx) & (q[w] ^ fy);
      diff |= t[w] ^ old[w];
    }
    advance(60 + words_ / 6);
    if (diff) {
      Word* u = tables_.sample(slot);
      const Word *v = sample(x >> 1), *z = sample(y >> 1);
      for (std::size_t w = 0; w < sampled_words_; ++w) u[w] = (v[w] ^ fx) & (z[w] ^ fy);
      g_.functions.erase(g_.hash[j], j);
      tables_.drop(g_.slot[j]);
      g_.slot[j] = slot;
      g_.hash[j] = digest(t, words_);
      marks_[j] |= kFunction;
    } else {
      tables_.drop(slot);
    }
  }
  if (marks_[j] & (kFunction | kTwin)) {
    const int same = same_function(full(j), g_.hash[j]);
    if (same >= 0 && same >> 1 != j) {
      const int m = same >> 1;
      if (final_before(m)) {
        if (g_.level[m] <= level) return forward(j, same);
      } else {
        marks_[m] |= kTwin;
      }
    }
    g_.functions.set(g_.hash[j], j);
  }
}

// Removes gates without users, starting from dead_ and fresh_.
void Engine::kill_unused() {
  dead_.insert(dead_.end(), fresh_.begin(), fresh_.end());
  while (!dead_.empty()) {
    const int k = dead_.back();
    dead_.pop_back();
    if (g_.refs[k] > 0 || g_.slot[k] < 0 || k <= inputs_) continue;
    if (moved_[k] < 0) {
      g_.structures.erase(fanin_key(g_.a[k], g_.b[k]), k);
      g_.functions.erase(g_.hash[k], k);
    }
    tables_.drop(g_.slot[k]);
    g_.slot[k] = -1;
    for (int x : {g_.a[k] >> 1, g_.b[k] >> 1})
      if (--g_.refs[x] == 0) dead_.push_back(x);
  }
}

// Lists the gates by level, keeping the previous order within a level.
void Engine::sort_gates() {
  auto& order = g_.order;
  order.insert(order.end(), fresh_.begin(), fresh_.end());
  fresh_.clear();
  count_.clear();
  std::size_t n = 0;
  for (int k : order) {
    if (g_.slot[k] < 0) {
      g_.unused.push_back(k);
      continue;
    }
    order[n++] = k;
    const auto level = static_cast<std::size_t>(g_.level[k]);
    if (count_.size() <= level) count_.resize(level + 1, 0);
    ++count_[level];
  }
  order.resize(n);
  int at = 0;
  for (int& c : count_) {
    const int next = at + c;
    c = at;
    at = next;
  }
  for (int k : order) g_.place[k] = count_[static_cast<std::size_t>(g_.level[k])]++;
  stack_.assign(order.begin(), order.end());
  for (int k : stack_) order[static_cast<std::size_t>(g_.place[k])] = k;
  analysed_ = false;
  advance(200 + 6 * n);
}

// Replaces gate k by a literal outside its fanout and brings the circuit up to date.
void Engine::substitute(int k, int lit) {
  if (lit >> 1 != k) {
    forward(k, lit);
    for (auto i = static_cast<std::size_t>(g_.place[k]) + 1; i < g_.order.size(); ++i) {
      const int j = g_.order[i];
      if (((marks_[g_.a[j] >> 1] | marks_[g_.b[j] >> 1]) & kAffectsUsers) | (marks_[j] & kTwin))
        update(j);
    }
    for (int& x : g_.outs) {
      const int old = x >> 1;
      if (moved_[old] < 0) continue;
      x = moved_[old] ^ (x & 1);
      ++g_.refs[x >> 1];
      if (--g_.refs[old] == 0) dead_.push_back(old);
    }
  }
  kill_unused();
  std::fill(marks_.begin(), marks_.end(), 0);
  std::fill(moved_.begin(), moved_.end(), -1);
  sort_gates();
}

Engine::Engine(std::uint64_t seed, const Aig& golden, const Settings& settings)
    : cfg_(settings),
      inputs_(static_cast<int>(golden.num_pis)),
      outputs_(static_cast<int>(golden.num_pos())),
      words_(table_words(golden.num_pis)),
      tables_(words_),
      rng_(seed) {
  if (golden.num_pis > kMaxInputs) throw std::invalid_argument("too many inputs");
  for (int i = 0; i <= inputs_; ++i) {
    const int s = tables_.get();
    Word* t = tables_.full(s);
    for (std::size_t w = 0; w < words_; ++w)
      t[w] = i == 0 ? 0 : i <= 6 ? kMasks[i - 1] : Word{0} - (w >> (i - 7) & 1);
    const Word hash = digest(t, words_);
    new_node(0, 0, 0, s, hash);
    g_.functions.set(hash, i);
  }
  copy(g_, base_);  // without gates, for load()
  std::swap(empty_, base_);
  take_sample(kLeastSample);
  load(golden);
  for (int x : g_.outs)
    for (std::size_t w = 0; w < words_; ++w) spec_.push_back(full(x >> 1)[w] ^ sign(x));
}

void Engine::load(const Aig& net) {
  if (static_cast<int>(net.num_pis) != inputs_ || static_cast<int>(net.num_pos()) != outputs_)
    throw std::invalid_argument("circuits differ in inputs or outputs");
  copy(empty_, g_);
  std::fill(keep_out_.begin(), keep_out_.end(), 0);
  Ints map;
  for (int i = 0; i <= inputs_; ++i) map.push_back(2 * i);
  const auto lit = [&](Lit x) { return map[lit_id(x)] ^ static_cast<int>(x & 1); };
  for (NodeId k = net.first_and(); k < net.num_nodes(); ++k)
    map.push_back(land(lit(net.fanin0[k]), lit(net.fanin1[k])));
  for (Lit x : net.pos) {
    g_.outs.push_back(lit(x));
    ++g_.refs[lit(x) >> 1];
  }
  kill_unused();
  std::fill(marks_.begin(), marks_.end(), 0);
  sort_gates();
}

Aig Engine::save() const {
  Aig net = Aig::with_inputs(static_cast<std::uint32_t>(inputs_));
  std::vector<Lit> map(static_cast<std::size_t>(g_.nodes()));
  for (int i = 0; i <= inputs_; ++i) map[i] = make_lit(static_cast<NodeId>(i));
  const auto lit = [&](int x) { return map[x >> 1] ^ static_cast<Lit>(x & 1); };
  for (int k : g_.order) {
    const Lit x = lit(g_.a[k]), y = lit(g_.b[k]);
    map[k] = net.add_and(std::min(x, y), std::max(x, y));
  }
  for (int x : g_.outs) net.add_po(lit(x));
  return net;
}

void Engine::remap(int goal) {
  load(remapper_.run(save(), goal, static_cast<int>(cfg_.remap_leaves),
                     static_cast<int>(cfg_.remap_cuts), rng_, clock_));
}

bool Engine::correct() const {
  for (int o = 0; o < outputs_; ++o)
    if (!same_table(full(g_.outs[o] >> 1), &spec_[o * words_], sign(g_.outs[o]), words_))
      return false;
  return true;
}

// ---- analysis --------------------------------------------------------------------------------

void Engine::analyse(int depth) {
  if (analysed_ && depth == target_) return;
  analysed_ = true;
  target_ = depth;
  required_.assign(static_cast<std::size_t>(g_.nodes()), depth);
  for (std::size_t i = g_.order.size(); i-- > 0;) {
    const int k = g_.order[i], need = required_[k] - 1;
    for (int x : {g_.a[k] >> 1, g_.b[k] >> 1}) required_[x] = std::min(required_[x], need);
  }
  advance(3 * g_.order.size());
}

// Gates that disappear when gate k is replaced and the kept nodes stay. Lists them in gone_.
int Engine::freed(int k, const int* keep, int count) {
  constexpr int kHeld = 1 << 20;
  touched_.clear();
  gone_.clear();
  stack_.assign(1, k);
  for (int i = 0; i < count; ++i) g_.refs[keep[i]] += kHeld;
  while (!stack_.empty()) {
    const int x = stack_.back();
    stack_.pop_back();
    gone_.push_back(x);
    for (int y : {g_.a[x] >> 1, g_.b[x] >> 1}) {
      touched_.push_back(y);
      if (--g_.refs[y] == 0 && y > inputs_) stack_.push_back(y);
    }
  }
  for (int y : touched_) ++g_.refs[y];
  for (int i = 0; i < count; ++i) g_.refs[keep[i]] -= kHeld;
  return static_cast<int>(gone_.size());
}

namespace {
// Re-evaluates the cone above a changed root, whose row 0 of `rows` is set. A gate without a
// changed operand keeps its value.
template <class Cone, class Table>
[[gnu::always_inline]] inline void propagate(const Cone& cone, std::size_t words, Word* rows,
                                             char* changed, Table table) {
  for (std::size_t j = 1; j < cone.size(); ++j) {
    const auto& s = cone[j];
    const bool cx = s.x >= 0 && changed[s.x], cy = s.y >= 0 && changed[s.y];
    changed[j] = 0;
    if (!cx && !cy) continue;
    const Word* p = cx ? rows + static_cast<std::size_t>(s.x) * words : table(s.a >> 1);
    const Word* q = cy ? rows + static_cast<std::size_t>(s.y) * words : table(s.b >> 1);
    const Word* old = table(s.node);
    const Word fp = sign(s.a), fq = sign(s.b);
    Word* r = rows + j * words;
    Word diff = 0;
    for (std::size_t w = 0; w < words; ++w) {
      r[w] = (p[w] ^ fp) & (q[w] ^ fq);
      diff |= r[w] ^ old[w];
    }
    changed[j] = diff != 0;
  }
}
}  // namespace

// Finds the fanout cone of gate k and the sampled patterns where flipping k changes an output.
void Engine::observe(int k) {
  cone_at_.assign(static_cast<std::size_t>(g_.nodes()), -1);
  cone_.clear();
  cone_at_[k] = 0;
  cone_.push_back({k, -1, -1, 0, 0});
  for (auto i = static_cast<std::size_t>(g_.place[k]) + 1; i < g_.order.size(); ++i) {
    const int j = g_.order[i], a = g_.a[j], b = g_.b[j];
    const int x = cone_at_[a >> 1], y = cone_at_[b >> 1];
    if ((x & y) == -1) continue;
    cone_at_[j] = static_cast<int>(cone_.size());
    cone_.push_back({j, x, y, a, b});
  }
  ends_.clear();
  for (int x : g_.outs)
    if (cone_at_[x >> 1] >= 0) ends_.push_back(cone_at_[x >> 1]);
  std::sort(ends_.begin(), ends_.end());
  ends_.erase(std::unique(ends_.begin(), ends_.end()), ends_.end());

  const std::size_t m = cone_.size(), words = sampled_words_;
  flipped_.resize(m * std::max(words, kBlock));
  changed_.resize(m);
  const Word* t = sample(k);
  for (std::size_t w = 0; w < words; ++w) flipped_[w] = ~t[w];
  changed_[0] = 1;
  propagate(cone_, words, flipped_.data(), changed_.data(),
            [&](int node) { return sample(node); });
  std::fill_n(care_.begin(), words, 0);
  for (int j : ends_) {
    if (!changed_[j]) continue;
    const Word* p = &flipped_[j * words];
    const Word* old = sample(cone_[j].node);
    for (std::size_t w = 0; w < words; ++w) care_[w] |= p[w] ^ old[w];
  }
  for (std::size_t w = 0; w < words; ++w) {
    on_[w] = care_[w] & t[w];
    off_[w] = care_[w] & ~t[w];
  }
  advance(100 + g_.order.size() + m * words / 2);
}

namespace {
// Values of a move on a stretch of patterns. table(node) is the stretch of a node.
template <std::size_t kWords, class Table>
[[gnu::always_inline]] inline void evaluate(const Move& m, Table table, Word* out) {
  std::array<std::array<Word, kWords>, 3> made;
  const auto operand = [&](int x) -> std::pair<const Word*, Word> {
    if (x >= 0) return {table(x >> 1), sign(x)};
    const int t = -1 - x;
    return {made[t & 3].data(), sign(t >> 2)};
  };
  for (int j = 0; j < m.gates; ++j) {
    const auto [p, fp] = operand(m.arg[j][0]);
    const auto [q, fq] = operand(m.arg[j][1]);
    for (std::size_t w = 0; w < kWords; ++w) made[j][w] = (p[w] ^ fp) & (q[w] ^ fq);
  }
  const auto [r, fr] = operand(m.root);
  for (std::size_t w = 0; w < kWords; ++w) out[w] = r[w] ^ fr;
}
}  // namespace

// Whether the outputs stay the same on all patterns when the observed gate k gets the values
// that value(from, out) writes for the block of words at `from`. If not, wrong_ has the failing
// patterns of the block wrong_from_.
template <class F>
bool Engine::check(int k, F value) {
  if (words_ == sampled_words_) return true;
  ++counts_.checked;
  const std::size_t blocks = words_ / kBlock;
  for (std::size_t i = 0; i < blocks; ++i) {
    const std::size_t at = (last_block_ + i) % blocks, from = at * kBlock;
    value(from, flipped_.data());
    const Word* t = full(k) + from;
    Word diff = 0;
    for (std::size_t w = 0; w < kBlock; ++w) diff |= flipped_[w] ^ t[w];
    if (!diff) continue;
    changed_[0] = 1;
    propagate(cone_, kBlock, flipped_.data(), changed_.data(),
                      [&](int node) { return full(node) + from; });
    wrong_.fill(0);
    diff = 0;
    for (int j : ends_) {
      if (!changed_[j]) continue;
      const Word* p = &flipped_[j * kBlock];
      const Word* old = full(cone_[j].node) + from;
      for (std::size_t w = 0; w < kBlock; ++w) {
        wrong_[w] |= p[w] ^ old[w];
        diff |= wrong_[w];
      }
    }
    if (!diff) continue;
    last_block_ = at;
    wrong_from_ = from;
    ++counts_.refuted;
    advance((i + 1) * (100 + cone_.size() * 3));
    return false;
  }
  advance(blocks * (30 + cone_.size() * 2));
  return true;
}

// Checks a candidate and learns from a failure.
bool Engine::check(int k, const Move& m) {
  const bool valid = check(k, [&](std::size_t from, Word* out) {
    evaluate<kBlock>(m, [&](int node) { return full(node) + from; }, out);
  });
  ++judged_;
  if (valid) return true;
  ++failed_checks_;
  std::size_t w = static_cast<std::size_t>(pick(kBlock));
  while (!wrong_[w]) w = (w + 1) % kBlock;
  learn(wrong_from_ + w, wrong_[w]);
  return false;
}

// Fills the sample with the patterns it had and random ones.
void Engine::take_sample(std::size_t words) {
  sampled_words_ = words;
  const std::size_t kept = std::min(sampled_.size(), words * 64);
  sampled_.resize(words * 64);
  next_sample_ = kept % sampled_.size();
  for (std::size_t j = 0; j < sampled_.size(); ++j)
    if (words == words_)
      sampled_[j] = static_cast<std::uint32_t>(j);
    else if (j >= kept)
      sampled_[j] = static_cast<std::uint32_t>(rng_() % (words_ * 64));
  tables_.resize_samples(words);
  for (int s = 0; s < static_cast<int>(tables_.rows()); ++s) {
    if (!tables_.used(s)) continue;
    const Word* t = tables_.full(s);
    Word* u = tables_.sample(s);
    for (std::size_t j = 0; j < sampled_.size(); ++j)
      u[j >> 6] |= (t[sampled_[j] >> 6] >> (sampled_[j] & 63) & 1) << (j & 63);
  }
  advance(tables_.rows() * sampled_.size());
}

// Reviews the size of the sample. Not between observe() and the use of its results.
void Engine::adapt_sample() {
  if (judged_ < 512 || words_ == kLeastSample) return;
  const double rate = static_cast<double>(failed_checks_) / judged_;
  judged_ = failed_checks_ = 0;
  const std::size_t most = std::min(kMostSample, words_);
  if (rate > cfg_.sample_grow && sampled_words_ < most)
    take_sample(sampled_words_ * 2);
  else if (rate < cfg_.sample_shrink && sampled_words_ > kLeastSample)
    take_sample(sampled_words_ / 2);
}

// Puts one pattern of the word into the sample, in place of the oldest.
void Engine::learn(std::size_t word, Word wrong) {
  const int bit = random_bit(wrong, rng_);
  const std::size_t j = next_sample_;
  next_sample_ = (next_sample_ + 1) % sampled_.size();
  sampled_[j] = static_cast<std::uint32_t>(word * 64 + static_cast<std::size_t>(bit));
  const Word mask = Word{1} << (j & 63);
  for (int s = 0; s < static_cast<int>(tables_.rows()); ++s) {
    if (!tables_.used(s)) continue;
    Word& t = tables_.sample(s)[j >> 6];
    t = (t & ~mask) | (tables_.full(s)[word] >> bit & 1) << (j & 63);
  }
  on_[j >> 6] &= ~mask;
  off_[j >> 6] &= ~mask;
  advance(5 * tables_.rows());
}

// ---- resubstitution --------------------------------------------------------------------------

// Sorts literals of the pool up to this level into up_, those that are 1 on every on-pattern,
// and down_, those that are 0 on every off-pattern.
void Engine::classify(int level) {
  up_.clear();
  down_.clear();
  for (int d : pool_) {
    if (g_.level[d] > level) continue;
    const Word* t = sample(d);
    Word v0 = 0, v1 = 0, v2 = 0, v3 = 0;
    const auto scan = [&](std::size_t from, std::size_t to) {
      for (std::size_t w = from; w < to; ++w) {
        v0 |= on_[w] & ~t[w];
        v1 |= on_[w] & t[w];
        v2 |= off_[w] & t[w];
        v3 |= off_[w] & ~t[w];
      }
      return v0 && v1 && v2 && v3;
    };
    if (scan(0, 4) || scan(4, sampled_words_)) continue;
    if (!v0) up_.push_back({2 * d, 0});
    if (!v1) up_.push_back({2 * d + 1, 0});
    if (!v2) down_.push_back({2 * d, 0});
    if (!v3) down_.push_back({2 * d + 1, 0});
  }
  advance(pool_.size() * (4 + sampled_words_ / 8));
}

// Pairs with x & y = 0 on the off set (conjunction), or x | y = 1 on the on set.
template <class F>
void Engine::pairs(std::vector<Factor>& list, bool conjunction, F found) {
  const std::size_t n = std::min(list.size(), static_cast<std::size_t>(cfg_.pair_factors));
  if (n < 2) return;
  rows_.resize(n * sampled_words_);
  for (std::size_t i = 0; i < n; ++i) {
    std::swap(list[i], list[i + pick(static_cast<int>(list.size() - i))]);
    // Patterns that this factor leaves to the other one.
    const Word* t = sample(list[i].lit >> 1);
    const Word flip = sign(list[i].lit) ^ (conjunction ? 0 : ~Word{0});
    const Sample& care = conjunction ? off_ : on_;
    Word* r = &rows_[i * sampled_words_];
    for (std::size_t w = 0; w < sampled_words_; ++w) r[w] = care[w] & (t[w] ^ flip);
  }
  const auto enough = static_cast<std::size_t>(cfg_.enough);
  std::size_t tried = 0;
  for (std::size_t i = 1; i < n && found_.size() < enough; ++i)
    for (std::size_t j = 0; j < i; ++j) {
      ++tried;
      const Word *p = &rows_[i * sampled_words_], *q = &rows_[j * sampled_words_];
      Word both = 0;
      for (std::size_t w = 0; w < 4; ++w) both |= p[w] & q[w];
      for (std::size_t w = 4; w < sampled_words_ && !both; w += 4)
        both |= (p[w] & q[w]) | (p[w + 1] & q[w + 1]) | (p[w + 2] & q[w + 2]) |
                (p[w + 3] & q[w + 3]);
      if (!both) found(list[i].lit, list[j].lit);
    }
  advance(n * sampled_words_ + tried * 2);
}

// Whether a move agrees with gate k on the observable patterns of the sample.
bool Engine::fits(int k, const Move& m) const {
  const Word* t = sample(k);
  for (std::size_t from = 0; from < sampled_words_; from += 8) {
    std::array<Word, 8> value;
    evaluate<8>(m, [&](int node) { return sample(node) + from; }, value.data());
    Word wrong = 0;
    for (std::size_t w = 0; w < 8; ++w) wrong |= (value[w] ^ t[from + w]) & care_[from + w];
    if (wrong) return false;
  }
  return true;
}

void Engine::offer(Move m, int k, int floor) {
  std::array<int, 6> keep;
  int n = 0;
  for (int i = 0; i < m.gates; ++i)
    for (int x : m.arg[i])
      if (x >= 0) keep[n++] = x >> 1;
  if (m.gates == 0) keep[n++] = m.root >> 1;
  m.gain = freed(k, keep.data(), n) - m.gates;
  if (m.gain < floor) return;
  if (floor < 0 && floor > INT_MIN / 2) m.gain = 0;  // any allowed uphill change is as good
  found_.push_back(m);
}

// Checks the candidates on all patterns, best gain first, and keeps the first valid one.
bool Engine::settle_candidates(int k) {
  for (int checks = static_cast<int>(cfg_.checks); checks > 0 && !found_.empty(); --checks) {
    std::size_t best = 0;
    int ties = 0;
    for (std::size_t i = 0; i < found_.size(); ++i) {
      if (found_[i].gain > found_[best].gain) ties = 0;
      if (found_[i].gain >= found_[best].gain && pick(++ties) == 0) best = i;
    }
    if (check(k, found_[best])) {
      best_ = found_[best];
      return true;
    }
    found_[best] = found_.back();
    found_.pop_back();
  }
  found_.clear();
  return false;
}

// Finds a replacement of gate k no deeper than `limit` that frees at least `floor` gates net.
bool Engine::resub(int k, int limit, int floor) {
  found_.clear();
  observe(k);
  const auto any = [&](const Sample& x) {
    Word all = 0;
    for (std::size_t w = 0; w < sampled_words_; ++w) all |= x[w];
    return all != 0;
  };
  while (!any(on_) || !any(off_)) {
    Move m;
    m.root = any(on_) ? 1 : 0;
    m.gain = 1;
    if (check(k, m)) {
      best_ = m;
      return true;
    }
    observe(k);
  }
  if (limit < 0) return false;
  pool_.clear();
  for (int d = 1; d <= inputs_; ++d) pool_.push_back(d);
  for (int d : g_.order) {
    if (g_.level[d] > limit) break;
    if (cone_at_[d] < 0 && !(joining_ && era_[d] == 1)) pool_.push_back(d);
  }
  const auto cap = static_cast<std::size_t>(cfg_.divisors);
  if (pool_.size() > cap) {
    for (std::size_t i = 0; i < cap; ++i)
      std::swap(pool_[i], pool_[i + pick(static_cast<int>(pool_.size() - i))]);
    pool_.resize(cap);
  }

  classify(limit);
  // Both lists follow the pool, so equal literals are close to each other.
  for (std::size_t i = 0, from = 0; i < up_.size(); ++i)
    for (std::size_t j = from; j < down_.size(); ++j)
      if (up_[i].lit == down_[j].lit) {
        Move m;
        m.root = up_[i].lit;
        offer(m, k, floor);
        from = j;
        break;
      }
  if (!found_.empty() && settle_candidates(k)) return true;
  if (limit < 1) return false;

  for (auto* list : {&up_, &down_})
    std::erase_if(*list, [&](const Factor& f) { return g_.level[f.lit >> 1] > limit - 1; });
  pairs(up_, true, [&](int x, int y) {
    if ((x == g_.a[k] && y == g_.b[k]) || (x == g_.b[k] && y == g_.a[k])) return;
    Move m;
    m.gates = 1;
    m.arg[0] = {x, y};
    m.root = Move::fresh(0);
    offer(m, k, floor);
  });
  pairs(down_, false, [&](int x, int y) {
    Move m;
    m.gates = 1;
    m.arg[0] = {x ^ 1, y ^ 1};
    m.root = Move::fresh(0, 1);
    offer(m, k, floor);
  });
  const bool any_gain = floor <= INT_MIN / 2;  // depth step: fewer new gates first
  const auto improving = [&] {
    return std::any_of(found_.begin(), found_.end(), [](const Move& m) { return m.gain > 0; });
  };
  if ((improving() || (any_gain && !found_.empty())) && settle_candidates(k)) return true;
  if (limit < 2) return !found_.empty() && settle_candidates(k);

  const int room = freed(k, nullptr, 0);
  if (room - 2 >= floor) {
    pack(limit - 2);
    two_gates(k, limit, floor);
    if (room - 3 >= floor) {
      exclusive(k, floor);
      multiplex(k, floor);
      if (cfg_.products >= 1) two_products(k, floor);
    }
  }
  return !found_.empty() && settle_candidates(k);
}

namespace {
Word gather_bits(Word x, Word mask) {
#ifdef __BMI2__
  return _pext_u64(x, mask);
#else
  Word r = 0;
  for (int i = 0; mask; mask &= mask - 1, ++i) r |= (x >> std::countr_zero(mask) & 1) << i;
  return r;
#endif
}
}  // namespace

// Moves with two or three gates look at many divisors many times. They use a short extract of
// the observable patterns, with both values in equal shares, and then check the whole sample.
void Engine::pack(int limit) {
  picks_.clear();
  packed_care_.fill(0);
  const auto start = static_cast<std::size_t>(pick(static_cast<int>(sampled_words_)));
  for (int part : {0, 2}) {
    int filled = 0;
    for (std::size_t i = 0; i < sampled_words_ && filled < 128; ++i) {
      const std::size_t w = (start + i) % sampled_words_;
      Word mask = part ? off_[w] : on_[w];
      if (!mask) continue;
      while (std::popcount(mask) > 128 - filled) mask &= mask - 1;
      picks_.push_back({static_cast<int>(w), filled, part, mask});
      filled += std::popcount(mask);
    }
    for (int i = 0; i < 2; ++i) {
      const int bits = std::clamp(filled - 64 * i, 0, 64);
      packed_care_[part + i] = bits == 64 ? ~Word{0} : (Word{1} << bits) - 1;
    }
  }
  packed_pool_.clear();
  packs_.clear();
  for (int d : pool_)
    if (g_.level[d] <= limit) {
      packed_pool_.push_back(d);
      packs_.push_back(packed(d));
    }
  advance(100 + packs_.size() * (3 + 2 * picks_.size()));
}

Engine::Pack Engine::packed(int node) const {
  const Word* t = sample(node);
  Pack out{};
  for (const Pick& p : picks_) {
    const Word bits = gather_bits(t[p.word], p.mask);
    const int at = p.part + (p.at >> 6), shift = p.at & 63;
    out[at] |= bits << shift;
    if (shift && at == p.part) out[at + 1] |= bits >> (64 - shift);
  }
  return out;
}

// As classify(), for up2_ and down2_ over the packed patterns that remain in `need`.
void Engine::classify_packed(const Pack& need) {
  up2_.clear();
  down2_.clear();
  for (std::size_t i = 0; i < packs_.size(); ++i) {
    const Pack& t = packs_[i];
    const Word v0 = (need[0] & ~t[0]) | (need[1] & ~t[1]), v1 = (need[0] & t[0]) | (need[1] & t[1]);
    const Word v2 = (need[2] & t[2]) | (need[3] & t[3]), v3 = (need[2] & ~t[2]) | (need[3] & ~t[3]);
    if (v0 && v1 && v2 && v3) continue;
    const int d = packed_pool_[i], row = static_cast<int>(i);
    if (!v0) up2_.push_back({2 * d, row});
    if (!v1) up2_.push_back({2 * d + 1, row});
    if (!v2) down2_.push_back({2 * d, row});
    if (!v3) down2_.push_back({2 * d + 1, row});
  }
  advance(3 * packs_.size());
}

template <class F>
void Engine::packed_pairs(std::vector<Factor>& list, const Pack& need, bool conjunction,
                          F found) {
  const std::size_t n = std::min(list.size(), static_cast<std::size_t>(cfg_.pair_factors));
  if (n < 2) return;
  rows_.resize(2 * n);
  const int part = conjunction ? 2 : 0;
  for (std::size_t i = 0; i < n; ++i) {
    std::swap(list[i], list[i + pick(static_cast<int>(list.size() - i))]);
    const Pack& t = packs_[list[i].row];
    const Word flip = sign(list[i].lit) ^ (conjunction ? 0 : ~Word{0});
    rows_[2 * i] = need[part] & (t[part] ^ flip);
    rows_[2 * i + 1] = need[part + 1] & (t[part + 1] ^ flip);
  }
  const auto enough = static_cast<std::size_t>(cfg_.enough);
  // Most pairs that agree on the extract also agree on the sample.
  int wrong = 4 * static_cast<int>(cfg_.enough);
  std::size_t tried = 0;
  for (std::size_t i = 1; i < n && found_.size() < enough && wrong > 0; ++i) {
    const Word p = rows_[2 * i], q = rows_[2 * i + 1];
    for (std::size_t j = 0; j < i; ++j)
      if (((p & rows_[2 * j]) | (q & rows_[2 * j + 1])) == 0 && !found(list[i].lit, list[j].lit))
        --wrong;
    tried += i;
  }
  advance(n * 4 + tried);
}

// outer & (x | y), outer & x & y and their duals: fix the outer literal, then solve the rest.
void Engine::two_gates(int k, int limit, int floor) {
  const auto outer = static_cast<std::size_t>(cfg_.outer_factors);
  for (int side = 0; side < 2; ++side) {
    std::vector<Factor>& list = side ? down_ : up_;
    for (std::size_t t = 0; t < std::min(outer, list.size()); ++t) {
      std::swap(list[t], list[t + pick(static_cast<int>(list.size() - t))]);
      const int p = list[t].lit;
      if (g_.level[p >> 1] >= limit) continue;
      const Pack u = packed(p >> 1);
      Pack need = packed_care_;
      const int part = side ? 0 : 2;
      for (int i = part; i < part + 2; ++i) need[i] &= u[i] ^ sign(p ^ side);
      const Word left = need[part] | need[part + 1];
      if (!left || (need[part] == packed_care_[part] && need[part + 1] == packed_care_[part + 1]))
        continue;
      classify_packed(need);
      for (int inner = 0; inner < 2; ++inner)
        packed_pairs(inner ? down2_ : up2_, need, !inner, [&](int x, int y) {
          Move m;
          m.gates = 2;
          m.arg[0] = {x ^ inner, y ^ inner};
          m.arg[1] = {p ^ side, Move::fresh(0, inner ^ side)};
          m.root = Move::fresh(1, side);
          if (!fits(k, m)) return false;
          offer(m, k, floor);
          return true;
        });
    }
  }
}

// x ^ y: the signature is linear, so the signatures of x and y must add up to that of k.
void Engine::exclusive(int k, int floor) {
  const auto signature = [&](const Pack& t) {
    return (t[0] & packed_care_[0]) ^ std::rotl(t[1] & packed_care_[1], 17) ^
           std::rotl(t[2] & packed_care_[2], 31) ^ std::rotl(t[3] & packed_care_[3], 47);
  };
  const Word ones = signature(packed_care_), key = signature(packed(k));
  matches_.clear();
  int checks = static_cast<int>(cfg_.xor_checks);
  for (std::size_t i = 0; i < packs_.size() && checks > 0; ++i) {
    const Word v = signature(packs_[i]);
    for (int inv = 0; inv < 2; ++inv) {
      const int other = matches_.find(v ^ key ^ (inv ? ones : 0));
      if (other < 0) continue;
      --checks;
      const int x = 2 * packed_pool_[i], y = 2 * packed_pool_[other] + inv;
      Move m;
      m.gates = 3;
      m.arg[0] = {x, y};
      m.arg[1] = {x ^ 1, y ^ 1};
      m.arg[2] = {Move::fresh(0, 1), Move::fresh(1, 1)};
      m.root = Move::fresh(2);
      if (fits(k, m)) offer(m, k, floor);
    }
    matches_.set(v, static_cast<int>(i));
  }
  advance(300 + 6 * packs_.size());
}

// s ? x : y for a few selectors s.
void Engine::multiplex(int k, int floor) {
  if (packs_.empty()) return;
  for (int t = static_cast<int>(cfg_.selectors); t > 0; --t) {
    const int row = pick(static_cast<int>(packs_.size())), s = packed_pool_[row];
    std::array<int, 2> data{-1, -1};
    for (int half = 0; half < 2; ++half) {
      Pack need;
      for (int i = 0; i < 4; ++i) need[i] = packed_care_[i] & (packs_[row][i] ^ sign(half));
      if (!(need[0] | need[1]) || !(need[2] | need[3])) break;  // the two-gate forms cover this
      int n = 0;
      for (std::size_t i = 0; i < packs_.size(); ++i) {
        const Pack& d = packs_[i];
        const Word same = (need[0] & ~d[0]) | (need[1] & ~d[1]) | (need[2] & d[2]) | (need[3] & d[3]);
        const Word opposite =
            (need[0] & d[0]) | (need[1] & d[1]) | (need[2] & ~d[2]) | (need[3] & ~d[3]);
        if (same && opposite) continue;
        if (pick(++n) == 0) data[half] = 2 * packed_pool_[i] + (same != 0);
      }
      if (data[half] < 0) break;
    }
    advance(4 * packs_.size());
    if (data[0] < 0 || data[1] < 0) continue;
    Move m;
    m.gates = 3;
    m.arg[0] = {2 * s, data[0] ^ 1};
    m.arg[1] = {2 * s + 1, data[1] ^ 1};
    m.arg[2] = {Move::fresh(0, 1), Move::fresh(1, 1)};
    m.root = Move::fresh(2);
    // s & ~x and ~s & ~y, joined: the value is 1 where the selected signal is.
    if (fits(k, m)) offer(m, k, floor);
  }
}

// (s & y) | (u & v) or its complement: fix a product that covers part of the patterns where the
// value is 1 and none of the others, then look for a pair that covers the rest.
void Engine::two_products(int k, int floor) {
  if (packs_.empty()) return;
  for (int t = static_cast<int>(cfg_.products); t > 0; --t) {
    const int phase = pick(2), on = phase ? 2 : 0, off = 2 - on;
    const int row = pick(static_cast<int>(packs_.size())), s = 2 * packed_pool_[row] + pick(2);
    const Pack& u = packs_[row];
    std::array<Word, 2> covered, excess;
    for (int i = 0; i < 2; ++i) {
      covered[i] = packed_care_[on + i] & (u[on + i] ^ sign(s));
      excess[i] = packed_care_[off + i] & (u[off + i] ^ sign(s));
    }
    advance(10);
    if (!(covered[0] | covered[1]) || !(excess[0] | excess[1])) continue;
    int most = 0, ties = 0, other = -1, other_row = -1;
    for (std::size_t i = 0; i < packs_.size(); ++i) {
      const Pack& d = packs_[i];
      const bool none = !((excess[0] & d[off]) | (excess[1] & d[off + 1]));
      const bool all = !((excess[0] & ~d[off]) | (excess[1] & ~d[off + 1]));
      if (none == all) continue;
      const Word flip = sign(all);
      const int n = std::popcount(covered[0] & (d[on] ^ flip)) +
                    std::popcount(covered[1] & (d[on + 1] ^ flip));
      if (n > most) ties = 0;
      if (n && n >= most && pick(++ties) == 0) {
        most = n;
        other = 2 * packed_pool_[i] + all;
        other_row = static_cast<int>(i);
      }
    }
    advance(4 * packs_.size());
    if (other < 0) continue;
    Pack need = packed_care_;
    for (int i = on; i < on + 2; ++i)
      need[i] &= ~((u[i] ^ sign(s)) & (packs_[other_row][i] ^ sign(other)));
    if (!(need[on] | need[on + 1])) continue;  // one gate would do
    classify_packed(need);
    packed_pairs(phase ? down2_ : up2_, need, !phase, [&](int x, int y) {
      Move m;
      m.gates = 3;
      m.arg[0] = {s, other};
      m.arg[1] = {x ^ phase, y ^ phase};
      m.arg[2] = {Move::fresh(0, 1), Move::fresh(1, 1)};
      m.root = Move::fresh(2, !phase);
      if (!fits(k, m)) return false;
      offer(m, k, floor);
      return true;
    });
  }
}

bool Engine::shrink(int depth, int slack, bool joint_too) {
  if (area() == 0) return false;
  adapt_sample();
  analyse(depth);
  if (cfg_.joint > 0 && joint_too) {
    const auto began = clock_;
    const bool turn = static_cast<double>(joint_work_) <=
                      cfg_.joint * static_cast<double>(area_work_);
    const bool made = turn ? joint(slack) : improve(g_.order[pick(area())], slack);
    area_work_ += clock_ - began;
    if (turn) joint_work_ += clock_ - began;
    return made;
  }
  const int k = g_.order[pick(area())];
  if (cfg_.refactor > 0 && uniform() < cfg_.refactor) {
    ++counts_.tried;
    const bool made = refactor(k, std::max(required_[k], g_.level[k]), slack);
    counts_.taken += made;
    return made;
  }
  return improve(k, slack);
}

// Area step at gate k. analyse() must be up to date.
bool Engine::improve(int k, int slack) {
  ++counts_.tried;
  if (!resub(k, std::max(required_[k], g_.level[k]), -slack)) return false;
  // Merging with a gate that is about to disappear could keep it and everything below it.
  freed(k, nullptr, 0);
  mark_cone(k);
  for (int y : gone_) keep_out_[y] = 1;
  for (int i = 0; i < best_.gates; ++i)
    for (int x : best_.arg[i])
      if (x >= 0) keep_out_[x >> 1] = 0;
  substitute(k, build(best_));
  ++counts_.taken;
  return true;
}

// ---- depth moves -----------------------------------------------------------------------------
//
// Each one rebuilds gate k at a lower level and returns whether it did. After a failure new
// gates may be left over; deepen() then restores the circuit.

// Rebuilds the conjunction at k from its leaves by arrival, opening critical shared gates.
bool Engine::balance(int k) {
  Ints& leaves = leaves_;
  leaves.assign(1, 2 * k);
  const auto cap = static_cast<std::size_t>(cfg_.balance_leaves);
  for (bool open = true; open && leaves.size() < cap;) {
    open = false;
    std::sort(leaves.begin(), leaves.end(), [&](int x, int y) {
      return g_.level[x >> 1] != g_.level[y >> 1] ? g_.level[x >> 1] > g_.level[y >> 1] : x < y;
    });
    for (int& leaf : leaves) {
      const int x = leaf;
      if ((x & 1) || (x >> 1) <= inputs_) continue;
      if (x != 2 * k && g_.refs[x >> 1] > 1 && g_.level[x >> 1] < g_.level[leaves[0] >> 1])
        continue;
      leaf = g_.a[x >> 1];
      leaves.push_back(g_.b[x >> 1]);
      open = true;
      break;
    }
  }
  std::sort(leaves.begin(), leaves.end());
  leaves.erase(std::unique(leaves.begin(), leaves.end()), leaves.end());
  levels_.clear();
  for (int x : leaves) levels_.push_back(g_.level[x >> 1]);
  advance(300);
  if (tree_level(levels_) >= g_.level[k]) return false;
  std::shuffle(leaves.begin(), leaves.end(), rng_);
  mark_cone(k);
  const int lit = tree(leaves);
  if (g_.level[lit >> 1] >= g_.level[k]) return false;
  substitute(k, lit);
  return true;
}

// k = x ? k[x=1] : k[x=0] for a late signal x on a critical path into k.
bool Engine::expand(int k) {
  int x = k;
  const int span = std::max(1, static_cast<int>(cfg_.expand_levels) - 2);
  for (int steps = 3 + pick(span); steps && x > inputs_; --steps) {
    int p = g_.a[x] >> 1, q = g_.b[x] >> 1;
    if (g_.level[p] < g_.level[q] || (g_.level[p] == g_.level[q] && pick(2))) std::swap(p, q);
    x = p;
  }
  if (x == 0 || g_.level[k] - g_.level[x] < 3) return false;
  // Gates between x and k, by level.
  std::vector<char>& between = seen_;
  between.assign(static_cast<std::size_t>(g_.nodes()), 0);
  between[x] = 1;
  Ints& path = next_;
  path.clear();
  for (auto i = static_cast<std::size_t>(g_.place[x] + 1);  // inputs: 0
       i <= static_cast<std::size_t>(g_.place[k]); ++i) {
    const int j = g_.order[i];
    if (!between[g_.a[j] >> 1] && !between[g_.b[j] >> 1]) continue;
    between[j] = 1;
    path.push_back(j);
  }
  // Only those below k.
  for (int j : path) between[j] = j == k;
  for (std::size_t i = path.size(); i-- > 0;)
    if (between[path[i]])
      for (int y : {g_.a[path[i]] >> 1, g_.b[path[i]] >> 1})
        if (std::binary_search(path.begin(), path.end(), y, [&](int p, int q) {
              return g_.place[p] < g_.place[q];
            }))
          between[y] = 1;
  mark_cone(k);
  std::array<int, 2> value;
  Ints& made = cofactor_;
  for (int v = 0; v < 2; ++v) {
    made.assign(static_cast<std::size_t>(g_.nodes()), -1);
    made[x] = v;
    const int nodes = g_.nodes();
    for (int j : path) {
      if (!between[j]) continue;
      const auto operand = [&](int y) {
        const int known = y >> 1 < nodes ? made[y >> 1] : -1;
        return known >= 0 ? known ^ (y & 1) : y;
      };
      made[j] = land(operand(g_.a[j]), operand(g_.b[j]));
    }
    value[v] = made[k];
  }
  const int s = 2 * x, lo = value[0], hi = value[1];
  // Skip a product when one cofactor implies the other.
  const auto implies = [&](int p, int q) {
    const Word *u = full(p >> 1), *v = full(q >> 1);
    for (std::size_t w = 0; w < words_; ++w)
      if ((u[w] ^ sign(p)) & ~(v[w] ^ sign(q))) return false;
    return true;
  };
  int r;
  if (implies(lo, hi))
    r = land(land(s, hi) ^ 1, lo ^ 1) ^ 1;
  else if (implies(hi, lo))
    r = land(land(s ^ 1, lo) ^ 1, hi ^ 1) ^ 1;
  else
    r = land(land(s, hi) ^ 1, land(s ^ 1, lo) ^ 1) ^ 1;
  if (!loose_ && g_.level[r >> 1] >= g_.level[k]) return false;
  substitute(k, r);
  return true;
}

namespace {

// The same for 2^(n-6) words. The scratch space takes 4 times as many.
template <class Cube>
void cover(const Word* on, const Word* upper, int n, std::vector<Cube>& cubes, std::size_t limit,
           Word* out, Word* scratch) {
  if (n <= 6) {
    out[0] = cover(on[0], upper[0], n, cubes, limit);
    return;
  }
  const std::size_t m = std::size_t{1} << (n - 6), h = m / 2;
  Word none = 0, all = ~Word{0};
  for (std::size_t i = 0; i < m; ++i) {
    none |= on[i];
    all &= upper[i];
  }
  if (!none || cubes.size() > limit) return std::fill(out, out + m, 0);
  if (!~all) {
    cubes.push_back({0, 0});
    return std::fill(out, out + m, ~Word{0});
  }
  const int v = n - 1;
  Word *x = scratch, *y = scratch + h, *c2 = scratch + 2 * h, *rest = scratch + 3 * h;
  const std::size_t first = cubes.size();
  for (std::size_t i = 0; i < h; ++i) x[i] = on[i] & ~upper[h + i];
  cover(x, upper, v, cubes, limit, out, rest);
  const std::size_t second = cubes.size();
  for (std::size_t i = 0; i < h; ++i) x[i] = on[h + i] & ~upper[i];
  cover(x, upper + h, v, cubes, limit, out + h, rest);
  const std::size_t third = cubes.size();
  for (std::size_t i = first; i < second; ++i) cubes[i].neg |= 1u << v;
  for (std::size_t i = second; i < third; ++i) cubes[i].pos |= 1u << v;
  for (std::size_t i = 0; i < h; ++i) {
    x[i] = (on[i] & ~out[i]) | (on[h + i] & ~out[h + i]);
    y[i] = upper[i] & upper[h + i];
  }
  cover(x, y, v, cubes, limit, c2, rest);
  for (std::size_t i = 0; i < h; ++i) {
    out[i] |= c2[i];
    out[h + i] |= c2[i];
  }
}

// Bit i of x moves to bit 8 * i.
Word spread_bits(Word x) {
#ifdef __BMI2__
  return _pdep_u64(x, 0x0101010101010101ull);
#else
  x = (x | x << 28) & 0x0000000f0000000full;
  x = (x | x << 14) & 0x0003000300030003ull;
  return (x | x << 7) & 0x0101010101010101ull;
#endif
}

}  // namespace

// Observable patterns of the cut in the on and off sets of the sample.
void Engine::patterns(const Ints& cut, std::vector<Word>& on, std::vector<Word>& off) {
  const auto n = static_cast<int>(cut.size());
  auto& marks = pattern_marks_;
  for (int kind : {1, 2}) marks[kind].assign(std::size_t{1} << n, 0);
  marks[0].resize(std::max(marks[0].size(), std::size_t{1} << n));
  marks[3].resize(marks[0].size());
  for (std::size_t at = 0; at < sampled_words_; ++at) {
    const Word care = on_[at] | off_[at];
    if (!care) continue;
    for (int from = 0; from < 64; from += 8) {
      if (!(care >> from & 255)) continue;
      // The cut patterns of eight assignments, a byte of each half per assignment.
      Word low = 0, high = 0;
      for (int i = 0; i < std::min(n, 8); ++i)
        low |= spread_bits(sample(cut[i])[at] >> from & 255) << i;
      for (int i = 8; i < n; ++i)
        high |= spread_bits(sample(cut[i])[at] >> from & 255) << (i - 8);
      const Word kind =
          spread_bits(on_[at] >> from & 255) | spread_bits(off_[at] >> from & 255) << 1;
      for (int i = 0; i < 64; i += 8)
        marks[kind >> i & 3][(low >> i & 255) | (high >> i & 255) << 8] = 1;
    }
  }
  std::fill(on.begin(), on.end(), 0);
  std::fill(off.begin(), off.end(), 0);
  for (std::size_t p = 0; p < std::size_t{1} << n; ++p) {
    on[p >> 6] |= static_cast<Word>(marks[1][p]) << (p & 63);
    off[p >> 6] |= static_cast<Word>(marks[2][p]) << (p & 63);
  }
  advance(60 * sampled_words_ + (std::size_t{2} << n));
}

// Whether a sum of products over the cut, or its complement, can replace the observed gate k.
bool Engine::holds(int k, const Ints& cut, const std::vector<Cube>& cubes, int inverted) {
  return check(k, [&](std::size_t from, Word* value) {
    std::fill(value, value + kBlock, 0);
    for (const Cube& q : cubes) {
      std::array<Word, kBlock> product;
      product.fill(~Word{0});
      for (unsigned left = q.pos | q.neg; left; left &= left - 1) {
        const int i = std::countr_zero(left);
        const Word* t = full(cut[i]) + from;
        const Word flip = sign(static_cast<int>(q.neg >> i));
        for (std::size_t w = 0; w < kBlock; ++w) product[w] &= t[w] ^ flip;
      }
      for (std::size_t w = 0; w < kBlock; ++w) value[w] |= product[w];
    }
    for (std::size_t w = 0; w < kBlock; ++w) value[w] ^= sign(inverted);
  });
}

// The cut patterns on which the last check failed must keep their value from now on.
void Engine::require_failed(int k, const Ints& cut, std::vector<Word>& on, std::vector<Word>& off) {
  for (std::size_t w = 0; w < kBlock; ++w)
    for (Word left = wrong_[w]; left; left &= left - 1) {
      const int bit = std::countr_zero(left);
      std::size_t p = 0;
      for (std::size_t i = 0; i < cut.size(); ++i)
        p |= (full(cut[i])[wrong_from_ + w] >> bit & 1) << i;
      auto& side = full(k)[wrong_from_ + w] >> bit & 1 ? on : off;
      side[p >> 6] |= Word{1} << (p & 63);
    }
}

// Rebuilds the observed gate k as an arrival-balanced sum of products over a cut. Cut patterns
// are don't-cares until the sample or a failed check shows that they matter.
bool Engine::collapse(int k) {
  Ints &cut = cut_, &next = next_;
  cut.assign(1, k);
  const auto size = static_cast<std::size_t>(3 + pick(static_cast<int>(cfg_.cut_leaves) - 2));
  std::vector<char>& seen = seen_;
  seen.assign(static_cast<std::size_t>(g_.nodes()), 0);
  while (true) {
    int at = -1;
    for (int i = 0; i < static_cast<int>(cut.size()); ++i)
      if (cut[i] > inputs_ && (at < 0 || g_.level[cut[i]] > g_.level[cut[at]])) at = i;
    if (at < 0) break;
    next.clear();
    for (int c : {g_.a[cut[at]] >> 1, g_.b[cut[at]] >> 1})
      if (!seen[c]) {
        seen[c] = 1;
        next.push_back(c);
      }
    if (cut.size() - 1 + next.size() > size) break;
    cut.erase(cut.begin() + at);
    cut.insert(cut.end(), next.begin(), next.end());
  }
  const auto n = static_cast<int>(cut.size());
  if (n < 3) return false;
  // Early signals become the top variables, so they are split first.
  std::sort(cut.begin(), cut.end(), [&](int x, int y) {
    return g_.level[x] != g_.level[y] ? g_.level[x] > g_.level[y] : x < y;
  });
  const std::size_t m = n > 6 ? std::size_t{1} << (n - 6) : 1;
  std::vector<Word>&on = cut_on_, &off = cut_off_, &upper = upper_;
  for (auto* v : {&on, &off, &upper, &cover_}) v->resize(m);
  arena_.resize(4 * m);
  std::vector<Cube>&chosen = best_cubes_, &cubes = cubes_;
  int inverted = 0;
  patterns(cut, on, off);
  for (int checks = static_cast<int>(cfg_.cut_checks);; --checks) {
    for (int s = 1 << n; n < 6 && s < 64; s *= 2) {
      on[0] |= on[0] << s;
      off[0] |= off[0] << s;
    }
    // Estimate the depth of both phases and build only the shallower one, if it helps.
    chosen.clear();
    int least = loose_ ? INT_MAX : g_.level[k];
    const auto limit = static_cast<std::size_t>(cfg_.cubes);
    for (int phase = 0; phase < 2; ++phase) {
      for (std::size_t i = 0; i < m; ++i) upper[i] = phase ? ~on[i] : ~off[i];
      cubes.clear();
      cover((phase ? off : on).data(), upper.data(), n, cubes, limit, cover_.data(),
            arena_.data());
      advance(100 + cubes.size() * (40 + 2 * m));
      if (cubes.size() > limit) continue;
      products_.clear();
      for (const Cube& q : cubes) {
        levels_.clear();
        for (unsigned left = q.pos | q.neg; left; left &= left - 1)
          levels_.push_back(g_.level[cut[std::countr_zero(left)]]);
        products_.push_back(tree_level(levels_));
      }
      const int level = tree_level(products_);
      if (level < least || (!chosen.empty() && level == least && cubes.size() < chosen.size())) {
        least = level;
        inverted = phase;
        chosen = cubes;
      }
    }
    if (chosen.empty() || checks <= 0) return false;
    if (holds(k, cut, chosen, inverted)) break;
    require_failed(k, cut, on, off);
  }
  mark_cone(k);
  products_.clear();
  for (const Cube& q : chosen) {
    leaves_.clear();
    for (unsigned left = q.pos | q.neg; left; left &= left - 1) {
      const int i = std::countr_zero(left);
      leaves_.push_back(2 * cut[i] + static_cast<int>(q.neg >> i & 1));
    }
    products_.push_back(tree(leaves_) ^ 1);
  }
  const int lit = tree(products_) ^ 1 ^ inverted;
  if (!loose_ && g_.level[lit >> 1] >= g_.level[k]) return false;
  substitute(k, lit);
  return true;
}

namespace {
// Factors a sum of products by algebraic division. leaf(i, negated) makes a literal, and
// join(terms, disjunction) a conjunction or disjunction.
template <class Cube, class Leaf, class Join>
int factored(std::vector<Cube> rest, Leaf& leaf, Join& join) {
  const auto divides = [](const Cube& q, const Cube& c) {
    return !(q.pos & ~c.pos) && !(q.neg & ~c.neg);
  };
  const auto same = [](const Cube& x, const Cube& y) { return x.pos == y.pos && x.neg == y.neg; };
  const auto product = [&](const Cube& c, Ints terms) {
    for (unsigned left = c.pos | c.neg; left; left &= left - 1) {
      const int i = std::countr_zero(left);
      terms.push_back(leaf(i, c.neg >> i & 1));
    }
    return join(terms, false);
  };
  Ints sum;
  while (rest.size() > 1) {
    // The most frequent literal gives the first divisor.
    std::array<int, 64> uses{};
    for (const Cube& c : rest)
      for (std::uint64_t left = c.pos | std::uint64_t{c.neg} << 32; left; left &= left - 1)
        ++uses[std::countr_zero(left)];
    const auto best = std::max_element(uses.begin(), uses.end());
    if (*best < 2) break;
    const std::uint64_t literal = std::uint64_t{1} << (best - uses.begin());
    const Cube one{static_cast<unsigned>(literal), static_cast<unsigned>(literal >> 32)};
    std::vector<Cube> divisor, quotient, left;
    Cube common{~0u, ~0u};
    for (const Cube& c : rest)
      if (divides(one, c)) {
        divisor.push_back(c);
        common.pos &= c.pos;
        common.neg &= c.neg;
      }
    for (Cube& c : divisor) c = {c.pos & ~common.pos, c.neg & ~common.neg};
    // Everything else that has this divisor as a factor joins the group.
    for (const Cube& c : rest) {
      if (!divides(divisor[0], c)) continue;
      const Cube q{c.pos & ~divisor[0].pos, c.neg & ~divisor[0].neg};
      if (std::all_of(divisor.begin(), divisor.end(), [&](const Cube& d) {
            const Cube whole{q.pos | d.pos, q.neg | d.neg};
            return !(q.pos & d.pos) && !(q.neg & d.neg) &&
                   std::any_of(rest.begin(), rest.end(), [&](const Cube& x) { return same(x, whole); });
          }))
        quotient.push_back(q);
    }
    for (const Cube& c : rest)
      if (std::none_of(quotient.begin(), quotient.end(), [&](const Cube& q) {
            return std::any_of(divisor.begin(), divisor.end(), [&](const Cube& d) {
              return same(c, Cube{q.pos | d.pos, q.neg | d.neg});
            });
          }))
        left.push_back(c);
    Ints terms{factored(divisor, leaf, join)};
    if (quotient.size() == 1) {
      sum.push_back(product(quotient[0], std::move(terms)));
    } else {
      terms.push_back(factored(quotient, leaf, join));
      sum.push_back(join(terms, false));
    }
    rest = std::move(left);
  }
  for (const Cube& c : rest) sum.push_back(product(c, {}));
  return join(sum, true);
}
}  // namespace

// Finds a reconvergent cut of gate k with up to `size` signals.
void Engine::open_cut(int k, std::size_t size) {
  Ints& cut = cut_;
  cut.assign(1, k);
  std::vector<char>& seen = seen_;
  seen.assign(static_cast<std::size_t>(g_.nodes()), 0);
  while (true) {
    // Open the leaf that adds the fewest signals.
    int at = -1, least = 3, ties = 0;
    for (int i = 0; i < static_cast<int>(cut.size()); ++i) {
      if (cut[i] <= inputs_) continue;
      const int cost = !seen[g_.a[cut[i]] >> 1] + !seen[g_.b[cut[i]] >> 1];
      if (cost > least) continue;
      ties = cost < least ? 1 : ties + 1;
      least = cost;
      if (pick(ties) == 0) at = i;
    }
    if (at < 0 || cut.size() - 1 + static_cast<std::size_t>(least) > size) break;
    const int x = cut[at];
    cut.erase(cut.begin() + at);
    for (int c : {g_.a[x] >> 1, g_.b[x] >> 1})
      if (!seen[c]) {
        seen[c] = 1;
        cut.push_back(c);
      }
  }
}

// Rebuilds gate k from the signals of a reconvergent cut, as a factored sum of products. The
// area grows by at most `slack`.
bool Engine::refactor(int k, int limit, int slack) {
  open_cut(k, static_cast<std::size_t>(
                  4 + pick(std::max(1, static_cast<int>(cfg_.cut_leaves) - 3))));
  return cut_.size() >= 3 && rebuild(k, limit, slack);
}

// The same from the signals in cut_, which must determine gate k.
bool Engine::rebuild(int k, int limit, int slack) {
  Ints& cut = cut_;
  const auto n = static_cast<int>(cut.size());
  std::shuffle(cut.begin(), cut.end(), rng_);
  const int gone = freed(k, cut.data(), n);
  advance(300);
  if (gone + slack < 2) return false;
  observe(k);
  const std::size_t m = n > 6 ? std::size_t{1} << (n - 6) : 1;
  std::vector<Word>&on = cut_on_, &off = cut_off_, &upper = upper_;
  for (auto* v : {&on, &off, &upper, &cover_}) v->resize(m);
  arena_.resize(4 * m);
  std::vector<Cube>&chosen = best_cubes_, &cubes = cubes_;
  int inverted = 0;
  patterns(cut, on, off);
  for (int checks = static_cast<int>(cfg_.cut_checks);; --checks) {
    for (int s = 1 << n; n < 6 && s < 64; s *= 2) {
      on[0] |= on[0] << s;
      off[0] |= off[0] << s;
    }
    // Existing signals may take the place of a few new gates.
    constexpr int kShared = 2;
    int least = gone + slack + kShared + 1;
    chosen.clear();
    for (int phase = 0; phase < 2; ++phase) {
      for (std::size_t i = 0; i < m; ++i) upper[i] = phase ? ~on[i] : ~off[i];
      cubes.clear();
      const auto most = static_cast<std::size_t>(cfg_.cubes);
      cover((phase ? off : on).data(), upper.data(), n, cubes, most, cover_.data(), arena_.data());
      advance(100 + cubes.size() * (100 + 2 * m));
      if (cubes.empty() || cubes.size() > most) continue;
      const auto leaf = [](int, unsigned) { return 0; };
      const auto join = [](const Ints& gates, bool) {
        int sum = std::max(0, static_cast<int>(gates.size()) - 1);
        for (int g : gates) sum += g;
        return sum;
      };
      const int gates = factored(cubes, leaf, join);
      if (gates < least) {
        least = gates;
        inverted = phase;
        chosen = cubes;
      }
    }
    if (chosen.empty() || checks <= 0) return false;
    if (holds(k, cut, chosen, inverted)) break;
    require_failed(k, cut, on, off);
  }
  const int before = area();
  copy(g_, base_);
  mark_cone(k);
  for (int y : gone_) keep_out_[y] = 1;
  ban_old();
  const auto leaf = [&](int i, unsigned negated) { return 2 * cut[i] + static_cast<int>(negated); };
  const auto join = [&](Ints& terms, bool disjunction) {
    if (disjunction)
      for (int& x : terms) x ^= 1;
    return tree(terms) ^ static_cast<int>(disjunction);
  };
  const int lit = factored(chosen, leaf, join) ^ inverted;
  bool made = g_.level[lit >> 1] <= limit;
  if (made) {
    substitute(k, lit);
    made = area() <= before + slack;
  } else {
    fresh_.clear();
    std::fill(marks_.begin(), marks_.end(), 0);
  }
  if (!made) copy(base_, g_);
  release(base_);
  analysed_ = false;
  return made;
}

// ---- joint area moves ------------------------------------------------------------------------
//
// One gate at a time cannot change a structure that several gates share: whichever is rebuilt,
// the others keep it alive. A joint move takes some gates of a small window (the roots) and bans
// every gate that only they use. It rebuilds the roots one after another. Each step keeps the
// outputs, so the don't-cares are those of the circuit at that moment, and later roots may use
// the new gates of earlier ones. The old gates disappear with the last root.

void Engine::ban_old() {
  if (!joining_) return;
  for (int k : g_.order)
    if (era_[k] == 1) keep_out_[k] = 1;
}

// Builds a function between `on` and ~`off` on the sample from the signals of pool_, up to a
// level and a number of gates. Returns its literal, or -1; then gates may be left over.
int Engine::decompose(const Sample& on, const Sample& off, int limit, int& budget) {
  const std::size_t words = sampled_words_;
  Word ones = 0, zeros = 0;
  for (std::size_t w = 0; w < words; ++w) {
    ones |= on[w];
    zeros |= off[w];
  }
  if (!ones) return 0;
  if (!zeros) return 1;
  if (limit < 0) return -1;
  struct Choice {
    int lit, left;  // patterns of the other value that a second factor has to exclude
  };
  std::array<std::vector<Choice>, 2> lists;  // for a conjunction and a disjunction
  for (int d : pool_) {
    if (g_.level[d] > limit) continue;
    const Word* t = sample(d);
    Word v0 = 0, v1 = 0, v2 = 0, v3 = 0;
    for (std::size_t w = 0; w < words; ++w) {
      v0 |= on[w] & ~t[w];
      v1 |= on[w] & t[w];
      v2 |= off[w] & t[w];
      v3 |= off[w] & ~t[w];
      if (v0 && v1 && v2 && v3) break;
    }
    if (!v0 && !v2) return 2 * d;
    if (!v1 && !v3) return 2 * d + 1;
    if (g_.level[d] >= limit) continue;
    if (!v0) lists[0].push_back({2 * d, 0});
    if (!v1) lists[0].push_back({2 * d + 1, 0});
    if (!v2) lists[1].push_back({2 * d, 0});
    if (!v3) lists[1].push_back({2 * d + 1, 0});
  }
  advance(pool_.size() * (4 + words / 4));
  if (budget < 1 || limit < 1) return -1;
  // f = x & rest, or f = x | rest. The rest is easiest when x settles many patterns.
  int side = -1;
  Choice first{};
  double most = 0;
  for (int i = 0; i < 2; ++i) {
    const Sample& other = i ? on : off;
    double all = 0;
    for (std::size_t w = 0; w < words; ++w) all += std::popcount(other[w]);
    auto& list = lists[static_cast<std::size_t>(i)];
    if (list.size() > 256) {
      std::shuffle(list.begin(), list.end(), rng_);
      list.resize(256);
    }
    for (Choice& c : list) {
      const Word* t = sample(c.lit >> 1);
      const Word flip = sign(c.lit) ^ (i ? ~Word{0} : 0);
      for (std::size_t w = 0; w < words; ++w) c.left += std::popcount(other[w] & (t[w] ^ flip));
      const double settled = (1 - c.left / all) * (0.7 + 0.3 * uniform());
      if (settled <= most) continue;
      most = settled;
      side = i;
      first = c;
    }
  }
  advance((lists[0].size() + lists[1].size()) * (4 + words / 2));
  const auto join = [&](int x, int y, int inverted) {
    const int before = static_cast<int>(fresh_.size());
    const int lit = land(x ^ inverted, y ^ inverted) ^ inverted;
    if (static_cast<int>(fresh_.size()) > before) {
      --budget;
      pool_.push_back(lit >> 1);
    }
    return lit;
  };
  if (side >= 0 && most > 0.15) {
    Sample rest = side ? on : off;
    const Word* t = sample(first.lit >> 1);
    const Word flip = sign(first.lit) ^ (side ? ~Word{0} : 0);
    for (std::size_t w = 0; w < words; ++w) rest[w] &= t[w] ^ flip;
    --budget;  // keep one gate for the join
    const int y = side ? decompose(rest, off, limit - 1, budget)
                       : decompose(on, rest, limit - 1, budget);
    ++budget;
    return y < 0 ? -1 : join(first.lit, y, side);
  }
  if (budget < 3 || limit < 2) return -1;
  // f = s ? f1 : f0, or f = s ^ rest, for the selector that leaves the least mixed halves.
  int chosen = -1;
  bool exclusive = false;
  double best = 1e18;
  const int count = static_cast<int>(pool_.size());
  for (int tries = std::min(48, count); tries > 0; --tries) {
    const int s = pool_[static_cast<std::size_t>(pick(count))];
    if (g_.level[s] > limit - 2) continue;
    const Word* t = sample(s);
    std::array<double, 4> n{};
    for (std::size_t w = 0; w < words; ++w) {
      n[0] += std::popcount(on[w] & t[w]);
      n[1] += std::popcount(off[w] & t[w]);
      n[2] += std::popcount(on[w] & ~t[w]);
      n[3] += std::popcount(off[w] & ~t[w]);
    }
    const double split = std::min(n[0], n[1]) + std::min(n[2], n[3]);
    const double same = std::min(n[0] + n[3], n[1] + n[2]);
    const double noise = 0.8 + 0.4 * uniform();
    if (split * noise < best) {
      best = split * noise;
      chosen = s;
      exclusive = same <= split;
    }
  }
  advance(48 * (4 + words));
  if (chosen < 0) return -1;
  const Sample t = [&] {
    Sample copy{};
    std::copy_n(sample(chosen), words, copy.begin());
    return copy;
  }();
  budget -= 3;
  Sample p{}, q{};
  int lit = -1;
  if (exclusive) {
    for (std::size_t w = 0; w < words; ++w) {
      p[w] = (on[w] & ~t[w]) | (off[w] & t[w]);
      q[w] = (off[w] & ~t[w]) | (on[w] & t[w]);
    }
    const int y = decompose(p, q, limit - 2, budget);
    budget += 3;
    if (y < 0) return -1;
    const int x = 2 * chosen;
    const int u = join(x, y, 0), v = join(x ^ 1, y ^ 1, 0);
    lit = join(u ^ 1, v ^ 1, 0);
  } else {
    for (std::size_t w = 0; w < words; ++w) {
      p[w] = on[w] & t[w];
      q[w] = off[w] & t[w];
    }
    const int high = decompose(p, q, limit - 2, budget);
    if (high < 0) return -1;
    for (std::size_t w = 0; w < words; ++w) {
      p[w] = on[w] & ~t[w];
      q[w] = off[w] & ~t[w];
    }
    const int low = decompose(p, q, limit - 2, budget);
    budget += 3;
    if (low < 0) return -1;
    const int x = 2 * chosen;
    const int u = join(x, high, 0), v = join(x ^ 1, low, 0);
    lit = join(u ^ 1, v ^ 1, 0) ^ 1;
  }
  return budget < 0 ? -1 : lit;
}

bool Engine::joint(int slack) {
  ++counts_.joint[0];
  const int before = area();
  if (before < 4) return false;
  open_cut(g_.order[pick(before)],
           static_cast<std::size_t>(5 + pick(std::max(1, static_cast<int>(cfg_.joint_leaves) - 4))));
  // Gates that depend on nothing but the cut.
  constexpr std::size_t kWindow = 60;
  std::vector<char>& inside = seen_;
  inside.assign(static_cast<std::size_t>(g_.nodes()), 0);
  for (int c : cut_) inside[c] = 1;
  window_.clear();
  for (int k : g_.order) {
    if (inside[k] || !inside[g_.a[k] >> 1] || !inside[g_.b[k] >> 1]) continue;
    inside[k] = 2;
    window_.push_back(k);
    if (window_.size() == kWindow) break;
  }
  advance(200 + 2 * g_.order.size());
  if (window_.size() < 3) return false;
  // The roots have a user outside.
  count_.assign(static_cast<std::size_t>(g_.nodes()), 0);
  for (int k : window_) {
    ++count_[g_.a[k] >> 1];
    ++count_[g_.b[k] >> 1];
  }
  roots_.clear();
  for (int k : window_)
    if (g_.refs[k] > count_[k]) roots_.push_back(k);
  if (roots_.size() < 2) return false;
  std::shuffle(roots_.begin(), roots_.end(), rng_);
  const int most = std::min(static_cast<int>(roots_.size()), static_cast<int>(cfg_.joint_roots));
  roots_.resize(static_cast<std::size_t>(2 + pick(most - 1)));
  // Gates that disappear with all of them.
  era_.assign(static_cast<std::size_t>(g_.nodes()), 0);
  stack_ = roots_;
  for (int k : roots_) era_[k] = 1;
  touched_.clear();
  int old = 0;
  while (!stack_.empty()) {
    const int k = stack_.back();
    stack_.pop_back();
    ++old;
    for (int x : {g_.a[k] >> 1, g_.b[k] >> 1}) {
      touched_.push_back(x);
      if (--g_.refs[x] == 0 && inside[x] == 2 && !era_[x]) {
        era_[x] = 1;
        stack_.push_back(x);
      }
    }
  }
  for (int x : touched_) ++g_.refs[x];
  if (old < static_cast<int>(cfg_.joint_least)) return false;
  ++counts_.joint[1];

  const int depth = target_;
  copy(g_, joint_base_);
  joining_ = true;
  const auto restart = [&] {
    fresh_.clear();
    std::fill(marks_.begin(), marks_.end(), 0);
    copy(joint_base_, g_);
  };
  bool made = true;
  for (int k : roots_) {
    if (g_.slot[k] < 0 || era_[k] != 1) continue;  // gone with an earlier one
    analyse(depth);
    const int limit = std::max(required_[k], g_.level[k]);
    int alive = 0;
    for (int j : g_.order) alive += era_[j] == 1;
    const int budget = before + slack - (area() - alive);  // new gates still allowed
    if (budget < 0) {
      made = false;
      break;
    }
    if (resub(k, limit, INT_MIN / 2) && best_.gates <= budget) {
      mark_cone(k);
      ban_old();
      substitute(k, build(best_));
      ++counts_.joint[2];
      continue;
    }
    bool done = false;
    for (int tries = 3; tries > 0 && budget > 3 && !done; --tries) {
      observe(k);
      pool_.clear();
      for (int d = 1; d <= inputs_; ++d) pool_.push_back(d);
      for (int d : g_.order)
        if (g_.level[d] < limit && cone_at_[d] < 0 && era_[d] != 1) pool_.push_back(d);
      const auto cap = static_cast<std::size_t>(cfg_.divisors);
      if (pool_.size() > cap) {
        std::shuffle(pool_.begin(), pool_.end(), rng_);
        pool_.resize(cap);
      }
      mark_cone(k);
      ban_old();
      copy(g_, base_);
      int left = budget;
      const Sample on = on_, off = off_;
      const int lit = decompose(on, off, limit, left);
      if (lit >= 0 && left >= 0 && g_.level[lit >> 1] <= limit) {
        const bool valid = check(k, [&](std::size_t from, Word* out) {
          const Word* t = full(lit >> 1) + from;
          for (std::size_t w = 0; w < kBlock; ++w) out[w] = t[w] ^ sign(lit);
        });
        if (valid) {
          substitute(k, lit);
          done = true;
        } else {
          std::size_t w = static_cast<std::size_t>(pick(kBlock));
          while (!wrong_[w]) w = (w + 1) % kBlock;
          learn(wrong_from_ + w, wrong_[w]);
        }
      }
      if (!done) {
        fresh_.clear();
        std::fill(marks_.begin(), marks_.end(), 0);
        // Numbers of dropped gates may be used again.
        copy(base_, g_);
      }
      release(base_);
    }
    if (done) {
      ++counts_.joint[3];
      continue;
    }
    // From the signals next to the old gates.
    cut_.clear();
    stack_.assign(1, k);
    inside.assign(static_cast<std::size_t>(g_.nodes()), 0);
    while (!stack_.empty()) {
      const int x = stack_.back();
      stack_.pop_back();
      for (int y : {g_.a[x] >> 1, g_.b[x] >> 1}) {
        if (inside[y]) continue;
        inside[y] = 1;
        if (y > inputs_ && era_[y] == 1)
          stack_.push_back(y);
        else
          cut_.push_back(y);
      }
    }
    if (cut_.size() >= 3 && cut_.size() <= 12 &&
        rebuild(k, limit, budget - freed(k, cut_.data(), static_cast<int>(cut_.size())))) {
      ++counts_.joint[4];
      continue;
    }
    ++counts_.joint[5];
    made = false;
    break;
  }
  if (made) {
    // Greedy results usually leave something to clean up.
    window_.clear();
    for (int k : g_.order) {
      if (era_[k] == 1) era_[k] = 0;
      if (era_[k] == 2) window_.push_back(k);
    }
    std::shuffle(window_.begin(), window_.end(), rng_);
    for (int k : window_)
      if (g_.slot[k] >= 0 && era_[k] == 2) {
        analyse(depth);
        improve(k, 0);
      }
    made = area() <= before + slack;
  }
  joining_ = false;
  if (made) {
    ++counts_.joint[6];
    counts_.joint[7] += area() < before;
  } else {
    restart();
  }
  release(joint_base_);
  analysed_ = false;
  return made;
}

// Applies one kind of depth move (as in Counts::deepened) to gate k.
bool Engine::deepen_at(int k, int kind) {
  switch (kind) {
    case 0: return balance(k);
    case 1: return expand(k);
    case 2:
      if (!resub(k, g_.level[k] - 1, INT_MIN / 2)) return false;
      mark_cone(k);
      substitute(k, build(best_));
      return true;
    default: return collapse(k);
  }
}

// Probability of trying each kind of depth move: its yield per work, relative to the best kind.
std::array<double, 4> Engine::kind_chances() const {
  std::array<double, 4> chance{};
  // One more win for each kind, so that a kind without wins yet is not judged too early.
  for (std::size_t i = 0; i < 4; ++i) chance[i] = (kind_wins_[i] + 1) / (kind_work_[i] + 1e6);
  const double best = *std::max_element(chance.begin(), chance.end());
  for (double& c : chance) c = std::max(cfg_.kind_least, std::pow(c / best, cfg_.kind_power));
  return chance;
}

bool Engine::deepen(int goal, double exchange, int samples) {
  adapt_sample();
  analyse(goal);
  Ints& nodes = nodes_;
  nodes.clear();
  for (int k : g_.order)
    if (g_.level[k] > std::max(1, required_[k])) nodes.push_back(k);
  if (nodes.empty()) return false;
  const auto before = static_cast<int>(nodes.size());
  const int size = area();
  std::shuffle(nodes.begin(), nodes.end(), rng_);
  // Gates that failed within the last depth_memory steps, with the same function and level, come
  // last and only while nothing else works.
  const long memory = static_cast<long>(cfg_.depth_memory);
  ++depth_steps_;
  const auto name = [&](int k) {
    return g_.hash[k] + static_cast<Word>(g_.level[k]) * 0x9e3779b97f4a7c15ull;
  };
  const auto stale = std::stable_partition(nodes.begin(), nodes.end(), [&](int k) {
                       const auto it = failed_.find(name(k));
                       return it == failed_.end() || depth_steps_ - it->second > memory;
                     }) - nodes.begin();
  copy(g_, base_);
  int chosen_kind = -1;
  double value = 1e18;
  const bool by_paths = cfg_.late_paths > 0 && uniform() < cfg_.late_paths;
  const double paths = by_paths ? long_paths(goal) : 0;
  // Rates the changed circuit, keeps it if it is the best one, and goes back.
  const auto rate = [&](int kind, bool made) {
    if (made) {
      // Long paths count as that many gates, so that the exchange rate keeps its meaning.
      const double left = by_paths ? before * long_paths(goal) / paths : late(goal);
      const double cost = area() - size + exchange * (left - before) + 1e-3 * uniform();
      if (cost < value) {
        value = cost;
        chosen_kind = kind;
        std::swap(chosen_, g_);
      }
    }
    if (made || !fresh_.empty()) {
      fresh_.clear();
      std::fill(marks_.begin(), marks_.end(), 0);
      copy(base_, g_);
      analysed_ = true;
    }
    return made;
  };
  long visited = 0;
  const auto chances = kind_chances();
  for (int i = 0; i < 4; ++i) {
    kind_work_[i] *= 1 - 1 / cfg_.kind_memory;
    kind_wins_[i] *= 1 - 1 / cfg_.kind_memory;
  }
  int observed = -1;  // resub() observes its gate, and collapse() needs an observed one
  const auto attempt = [&](int k, int kind) {
    const auto began = clock_;
    if (kind == 3 && observed != k) observe(k);
    if (kind >= 2) observed = k;
    const bool made = rate(kind, deepen_at(k, kind));
    kind_work_[kind] += static_cast<double>(clock_ - began);
    return made;
  };
  skipped_.clear();
  for (int k : nodes) {
    if (samples <= 0 || (visited++ >= stale && chosen_kind >= 0)) break;
    bool any = false;
    unsigned left = 0;
    for (int kind = 0; kind < 4; ++kind)
      if (chances[kind] >= 1 || uniform() < chances[kind])
        any |= attempt(k, kind);
      else
        left |= 1u << kind;
    samples -= any;
    if (any) continue;
    if (left)
      skipped_.emplace_back(k, left);
    else if (memory)
      failed_[name(k)] = depth_steps_;
  }
  // Nothing worked: try what was left out.
  for (const auto& [k, left] : skipped_) {
    if (chosen_kind >= 0) break;
    bool any = false;
    for (int kind = 0; kind < 4; ++kind)
      if (left >> kind & 1) any |= attempt(k, kind);
    if (memory && !any) failed_[name(k)] = depth_steps_;
  }
  if (failed_.size() > 100000) failed_.clear();
  release(base_);
  if (chosen_kind < 0) return false;
  ++counts_.deepened[static_cast<std::size_t>(chosen_kind)];
  ++kind_wins_[static_cast<std::size_t>(chosen_kind)];
  std::swap(g_, chosen_);
  release(chosen_);
  analysed_ = false;
  return true;
}

void Engine::shake(int moves) {
  failed_.clear();
  adapt_sample();
  loose_ = true;
  for (; moves > 0 && area() > 0; --moves) {
    int k = g_.order[pick(area())];
    if (cfg_.retry_critical > 0 && uniform() < cfg_.retry_critical) {
      analyse(depth());
      Ints& critical = nodes_;
      critical.clear();
      for (int j : g_.order)
        if (g_.level[j] >= required_[j]) critical.push_back(j);
      if (!critical.empty()) k = critical[pick(static_cast<int>(critical.size()))];
    }
    copy(g_, base_);
    const auto rebuild = [&](int kind) {
      if (kind == 3) observe(k);
      if (deepen_at(k, kind)) return true;
      if (!fresh_.empty()) {
        fresh_.clear();
        std::fill(marks_.begin(), marks_.end(), 0);
        copy(base_, g_);
      }
      return false;
    };
    const int first = pick(2) ? 1 : 3;
    if (!rebuild(first)) rebuild(4 - first);
    release(base_);
    analysed_ = false;
  }
  loose_ = false;
}

void Engine::back() {
  copy(marked_, g_);
  analysed_ = false;
}

int Engine::late(int goal) {
  Ints& need = levels_;
  need.assign(static_cast<std::size_t>(g_.nodes()), goal);
  int n = 0;
  for (std::size_t i = g_.order.size(); i-- > 0;) {
    const int k = g_.order[i];
    for (int x : {g_.a[k] >> 1, g_.b[k] >> 1}) need[x] = std::min(need[x], need[k] - 1);
    n += g_.level[k] > std::max(1, need[k]);
  }
  advance(3 * g_.order.size());
  return n;
}

double Engine::long_paths(int goal) {
  Ints& need = levels_;
  need.assign(static_cast<std::size_t>(g_.nodes()), goal);
  for (std::size_t i = g_.order.size(); i-- > 0;) {
    const int k = g_.order[i];
    for (int x : {g_.a[k] >> 1, g_.b[k] >> 1}) need[x] = std::min(need[x], need[k] - 1);
  }
  // Paths from the outputs to each node on which every node is late.
  paths_.assign(static_cast<std::size_t>(g_.nodes()), 0);
  for (int x : g_.outs)
    if (g_.level[x >> 1] > goal) ++paths_[x >> 1];
  double sum = 0;
  for (std::size_t i = g_.order.size(); i-- > 0;) {
    const int k = g_.order[i];
    if (paths_[k] == 0) continue;
    for (int x : {g_.a[k] >> 1, g_.b[k] >> 1}) {
      if (g_.level[x] <= need[x]) continue;
      if (x <= inputs_)
        sum += paths_[k];
      else
        paths_[x] += paths_[k];
    }
  }
  advance(5 * g_.order.size());
  return std::log2(1 + sum);
}

}  // namespace aig::search
