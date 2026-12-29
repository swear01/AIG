#include "cpu/rewriter.hpp"

#include "cpu/structures.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <cstring>
#include <utility>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "refactor/factor.hpp"
#include "rwr/rwr.hpp"

#ifdef __GNUC__
#pragma GCC diagnostic ignored "-Wpsabi"  // vectors only pass between functions that are inlined
#endif

namespace aig::cpu {
namespace {

using Four [[gnu::vector_size(32)]] = std::uint64_t;
[[gnu::always_inline]] inline Four four(const std::uint64_t* p) {
  Four v;
  std::memcpy(&v, p, sizeof v);
  return v;
}
[[gnu::always_inline]] inline bool none(Four v) {
#ifdef __AVX2__
  return _mm256_testz_si256(reinterpret_cast<__m256i>(v), reinterpret_cast<__m256i>(v));
#else
  return !(v[0] | v[1] | v[2] | v[3]);
#endif
}
// Whether a difference, given four words at a time, is zero everywhere.
template <class Difference>
[[gnu::always_inline]] inline bool none(std::size_t words, Difference difference) {
  for (std::size_t w = 0; w < words; w += 4)
    if (!none(difference(w))) return false;
  return true;
}

constexpr int kGone = -2, kEmpty = -1;

std::uint16_t exchange(std::uint16_t t, int x, int y) {
  const int shift = (1 << y) - (1 << x);
  const unsigned high = rwr::kVarTruth[static_cast<std::size_t>(x)] &
                        ~static_cast<unsigned>(rwr::kVarTruth[static_cast<std::size_t>(y)]);
  const unsigned moved = (t ^ static_cast<unsigned>(t) >> shift) & high;
  return static_cast<std::uint16_t>(t ^ moved ^ moved << shift);
}

std::size_t scatter(int x, int y) {
  return (static_cast<std::uint64_t>(x) << 32 | static_cast<unsigned>(y)) *
             0x9e3779b97f4a7c15ull >> 32;
}

int trivial(int x, int y) {  // x <= y
  if (x == 0 || x == (y ^ 1)) return 0;
  return x == 1 || x == y ? y : -1;
}

}  // namespace

int Rewriter::resolve(int lit) const {
  while (moved_[lit >> 1] >= 0) lit = moved_[lit >> 1] ^ (lit & 1);
  return lit;
}

int Rewriter::find(int x, int y) const {
  if (x > y) std::swap(x, y);
  const std::size_t mask = table_.size() - 1;
  for (std::size_t at = scatter(x, y) & mask; table_[at] != kEmpty; at = (at + 1) & mask) {
    const int k = table_[at];
    if (k >= 0 && a_[k] == x && b_[k] == y) return k;
  }
  return -1;
}

void Rewriter::put(int k) {
  if (2 * taken_ > table_.size()) {  // a search ends at an empty slot, so many must remain
    std::vector<int> old(2 * table_.size(), kEmpty);
    old.swap(table_);
    taken_ = 0;
    for (int x : old)
      if (x >= 0) put(x);
  }
  const std::size_t mask = table_.size() - 1;
  std::size_t at = scatter(a_[k], b_[k]) & mask;
  while (table_[at] >= 0) at = (at + 1) & mask;
  taken_ += table_[at] == kEmpty;
  table_[at] = k;
}

void Rewriter::note_users(int k) {
  const int p = a_[k] >> 1, q = b_[k] >> 1;
  for (int x : {p, q}) {
    users_.push_back({k, p ^ q ^ x, first_user_[x]});
    first_user_[x] = static_cast<int>(users_.size()) - 1;
  }
}

void Rewriter::take_out(int k) {
  const std::size_t mask = table_.size() - 1;
  for (std::size_t at = scatter(a_[k], b_[k]) & mask; table_[at] != kEmpty; at = (at + 1) & mask)
    if (table_[at] == k) {
      table_[at] = kGone;
      return;
    }
}

// Gates without users after gate k is gone, k included. Lowers the counts below them.
int Rewriter::release(int k) {
  int n = 0;
  stack_.assign(1, k);
  while (!stack_.empty()) {
    const int x = stack_.back();
    stack_.pop_back();
    mark_[x] = stamp_;
    ++n;
    for (int y : {a_[x] >> 1, b_[x] >> 1})
      if (--refs_[y] == 0 && y > inputs_) stack_.push_back(y);
  }
  steps_ += static_cast<std::uint64_t>(n);
  return n;
}

void Rewriter::restore(int k) {
  stack_.assign(1, k);
  while (!stack_.empty()) {
    const int x = stack_.back();
    stack_.pop_back();
    for (int y : {a_[x] >> 1, b_[x] >> 1})
      if (refs_[y]++ == 0 && y > inputs_) stack_.push_back(y);
  }
}

// Removes a gate without users and all that only it used.
void Rewriter::remove(int k) {
  stack_.assign(1, k);
  while (!stack_.empty()) {
    const int x = stack_.back();
    stack_.pop_back();
    state_[x] = 2;
    take_out(x);
    for (int y : {a_[x] >> 1, b_[x] >> 1})
      if (--refs_[y] == 0 && y > inputs_ && state_[y] != 2) stack_.push_back(y);
  }
}

int Rewriter::gate(int x, int y) {
  if (x > y) std::swap(x, y);
  if (const int t = trivial(x, y); t >= 0) return t;
  if (const int k = find(x, y); k >= 0 && state_[k] == 1) return 2 * k;
  const int k = static_cast<int>(a_.size());
  a_.push_back(x);
  b_.push_back(y);
  level_.push_back(1 + std::max(level_[x >> 1], level_[y >> 1]));
  refs_.push_back(0);
  required_.push_back(INT_MAX);
  moved_.push_back(-1);
  state_.push_back(1);
  mark_.push_back(0);
  kept_.push_back(0);
  cuts_.resize(cuts_.size() + static_cast<std::size_t>(stride_));
  ++refs_[x >> 1];
  ++refs_[y >> 1];
  put(k);
  if (stride_ > 1) enumerate(k, stride_ - 1);
  if (!first_user_.empty()) {
    first_user_.push_back(-1);
    note_users(k);
  }
  return 2 * k;
}

void Rewriter::enumerate(int k, int limit) {
  found_.clear();
  const int x = a_[k] >> 1, y = b_[k] >> 1;
  const Cut* const p = &cuts_[static_cast<std::size_t>(x) * stride_];
  const Cut* const q = &cuts_[static_cast<std::size_t>(y) * stride_];
  const unsigned fx = a_[k] & 1 ? 0xffff : 0, fy = b_[k] & 1 ? 0xffff : 0;
  for (int i = 0; i < kept_[x]; ++i)
    for (int j = 0; j < kept_[y]; ++j) {
      const Cut &u = p[i], &v = q[j];
      if (std::popcount(u.signature | v.signature) > 4) continue;
      Cut c;
      std::array<int, 4> at_u{}, at_v{};
      int n = 0, s = 0, t = 0;
      bool fits = true;
      while (s < u.size || t < v.size) {
        if (n == 4) {
          fits = false;
          break;
        }
        const int l = s < u.size ? u.leaf[s] : INT_MAX, r = t < v.size ? v.leaf[t] : INT_MAX;
        c.leaf[n] = std::min(l, r);
        if (l <= r) at_u[s++] = n;
        if (r <= l) at_v[t++] = n;
        ++n;
      }
      if (!fits) continue;
      c.size = static_cast<std::uint8_t>(n);
      c.signature = u.signature | v.signature;
      const auto inside = [](const Cut& d, const Cut& e) {
        return d.size <= e.size && !(d.signature & ~e.signature) &&
               std::includes(e.leaf.begin(), e.leaf.begin() + e.size, d.leaf.begin(),
                             d.leaf.begin() + d.size);
      };
      if (std::any_of(found_.begin(), found_.end(), [&](const Cut& d) { return inside(d, c); }))
        continue;
      std::erase_if(found_, [&](const Cut& d) { return inside(c, d); });
      std::uint16_t tu = u.table, tv = v.table;
      for (int w = u.size; w-- > 0;)
        if (at_u[w] != w) tu = exchange(tu, w, at_u[w]);
      for (int w = v.size; w-- > 0;)
        if (at_v[w] != w) tv = exchange(tv, w, at_v[w]);
      c.table = static_cast<std::uint16_t>((tu ^ fx) & (tv ^ fy));
      if (static_cast<int>(found_.size()) < limit) found_.push_back(c);
    }
  Cut* const to = &cuts_[static_cast<std::size_t>(k) * stride_];
  Cut self;
  self.size = 1;
  self.leaf[0] = k;
  self.table = rwr::kVarTruth[0];
  self.signature = 1u << (k & 31);
  to[0] = self;  // first, so that the cuts near the gate come first above
  std::copy(found_.begin(), found_.end(), to + 1);
  kept_[k] = static_cast<std::uint8_t>(found_.size() + 1);
  steps_ += static_cast<std::uint64_t>(kept_[x]) * kept_[y] / 2;
}

bool Rewriter::rewrite(int k, const Options& options, std::mt19937_64& rng) {
  const Cut* const cuts = &cuts_[static_cast<std::size_t>(k) * stride_];
  trial_root_ = k;
  int best = options.least - 1, ties = 0;
  std::array<std::uint32_t, 4> best_inputs{};
  const rwr::Subgraph* chosen = nullptr;
  std::uint8_t best_phase = 0;
  int direct = -1;  // a leaf or constant that equals the gate
  for (int i = 1; i < kept_[k]; ++i) {
    const Cut& c = cuts[i];
    bool alive = true;
    for (int j = 0; j < c.size; ++j) alive &= state_[c.leaf[j]] == 1;
    if (!alive) continue;
    rwr::NpnInfo info = rwr::npn_lookup(c.table);
    if (info.cls == 0) {  // the library lists some functions by their complement only
      info = rwr::npn_lookup(static_cast<std::uint16_t>(~c.table));
      info.phase ^= 16;
    }
    std::array<std::uint32_t, 4> leaves{};
    for (int j = 0; j < c.size; ++j) {
      leaves[j] = static_cast<std::uint32_t>(2 * c.leaf[j]);
      ++refs_[c.leaf[j]];
    }
    ++stamp_;
    const int saved = release(k);
    if (c.table == 0 || c.table == 0xffff) {
      if (saved > best) best = saved, direct = c.table != 0, chosen = nullptr, ties = 0;
    }
    for (int j = 0; j < c.size; ++j) {
      const std::uint16_t v = rwr::kVarTruth[static_cast<std::size_t>(j)];
      if (c.table != v && c.table != static_cast<std::uint16_t>(~v)) continue;
      if (saved > best && level_[c.leaf[j]] <= required_[k]) {
        best = saved;
        direct = 2 * c.leaf[j] + (c.table != v);
        chosen = nullptr;
        ties = 0;
      }
    }
    if (saved >= options.least) {
      const auto inputs =
          rwr::canonical_inputs(rwr::permutation(info.perm), info.phase, leaves);
      for (const rwr::Subgraph& g : structures(info.cls)) {
        trial_levels_.clear();
        trial_failed_ = false;
        trial_cost_ = 0;
        trial_limit_ = saved - std::max(best, options.least);
        const auto lit = rwr::instantiate(
            g, info.phase, inputs,
            [&](std::uint32_t x, std::uint32_t y) {
              return static_cast<std::uint32_t>(
                  try_gate(static_cast<int>(x), static_cast<int>(y)));
            },
            [&] { return trial_failed_; });
        if (trial_failed_ || level(static_cast<int>(lit)) > required_[k]) continue;
        const int gain = saved - trial_cost_;
        if (gain == best && (chosen || direct >= 0) && rng() % static_cast<unsigned>(++ties + 1))
          continue;
        if (gain > best) ties = 0;
        best = gain;
        chosen = &g;
        direct = -1;
        best_inputs = inputs;
        best_phase = info.phase;
      }
    }
    restore(k);
    for (int j = 0; j < c.size; ++j) --refs_[c.leaf[j]];
  }
  if (!chosen && direct < 0) return false;
  int lit = direct;
  if (chosen)
    lit = static_cast<int>(rwr::instantiate(*chosen, best_phase, best_inputs,
                                            [&](std::uint32_t x, std::uint32_t y) {
                                              return static_cast<std::uint32_t>(
                                                  gate(static_cast<int>(x), static_cast<int>(y)));
                                            }));
  return replace(k, lit);
}

bool Rewriter::replace(int k, int lit) {
  if (lit >> 1 == k) return false;
  moved_[k] = lit;
  refs_[lit >> 1] += refs_[k];
  refs_[k] = 0;
  remove(k);
  return true;
}

// Prices a conjunction. More than trial_limit_ gates, or the gate to be replaced, fail.
int Rewriter::try_gate(int x, int y) {
  if (x > y) std::swap(x, y);
  steps_ += 4;
  if (const int t = trivial(x, y); t >= 0) return t;
  if (y >> 1 < kNew) {
    const int twin = find(x, y);
    if (twin == trial_root_) {
      trial_failed_ = true;
      return 0;
    }
    if (twin >= 0 && state_[twin] == 1) {
      trial_cost_ += mark_[twin] == stamp_;  // it would have disappeared
      trial_failed_ = trial_cost_ > trial_limit_;
      return 2 * twin;
    }
  }
  trial_failed_ = ++trial_cost_ > trial_limit_;
  trial_levels_.push_back(1 + std::max(level(x), level(y)));
  return 2 * (kNew + static_cast<int>(trial_levels_.size()) - 1);
}

// Finds a reconvergent cut of gate k with at most so many signals, and the cone above it.
void Rewriter::open_cut(int k, std::size_t most) {
  where_.resize(a_.size(), -1);
  cut_.assign(1, k);
  cone_.clear();
  while (true) {
    // Open the leaf that adds the fewest signals, and the latest of these.
    int at = -1, least = 3;
    for (std::size_t i = 0; i < cut_.size(); ++i) {
      const int x = cut_[i];
      if (x <= inputs_) continue;
      const int cost = (where_[a_[x] >> 1] < 0) + (where_[b_[x] >> 1] < 0);
      if (cost < least ||
          (cost == least && level_[x] > level_[cut_[static_cast<std::size_t>(at)]])) {
        least = cost;
        at = static_cast<int>(i);
      }
    }
    if (at < 0 || cut_.size() - 1 + static_cast<std::size_t>(least) > most) break;
    const int x = cut_[static_cast<std::size_t>(at)];
    cut_.erase(cut_.begin() + at);
    cone_.push_back(x);
    for (int y : {a_[x] >> 1, b_[x] >> 1})
      if (where_[y] < 0) {
        where_[y] = 0;
        cut_.push_back(y);
      }
  }
}

// Complete tables of the cut and its cone, from the leaves up. where_ is their place.
std::size_t Rewriter::tables(std::size_t leaves, std::size_t least_words) {
  const std::size_t words =
      std::max(least_words, leaves <= 6 ? 1 : std::size_t{1} << (leaves - 6));
  // By level, then by number: short lists, sorted by insertion.
  order_.clear();
  for (int x : cone_) {
    const auto key = static_cast<std::uint64_t>(level_[x]) << 32 | static_cast<unsigned>(x);
    std::size_t at = order_.size();
    order_.push_back(key);
    for (; at > 0 && order_[at - 1] > key; --at) order_[at] = order_[at - 1];
    order_[at] = key;
  }
  for (std::size_t i = 0; i < cone_.size(); ++i)
    cone_[i] = static_cast<int>(order_[i] & 0xffffffff);
  words_.resize((leaves + cone_.size()) * words);
  constexpr std::array<std::uint64_t, 6> kVar{0xaaaaaaaaaaaaaaaaull, 0xccccccccccccccccull,
                                              0xf0f0f0f0f0f0f0f0ull, 0xff00ff00ff00ff00ull,
                                              0xffff0000ffff0000ull, 0xffffffff00000000ull};
  for (std::size_t i = 0; i < leaves; ++i) {
    where_[cut_[i]] = static_cast<int>(i);
    for (std::size_t w = 0; w < words; ++w)
      words_[i * words + w] = i < 6 ? kVar[i] : std::uint64_t{0} - (w >> (i - 6) & 1);
  }
  for (std::size_t i = 0; i < cone_.size(); ++i) {
    const int x = cone_[i];
    where_[x] = static_cast<int>(leaves + i);
    const std::uint64_t* p = &words_[static_cast<std::size_t>(where_[a_[x] >> 1]) * words];
    const std::uint64_t* q = &words_[static_cast<std::size_t>(where_[b_[x] >> 1]) * words];
    const std::uint64_t fp = std::uint64_t{0} - static_cast<std::uint64_t>(a_[x] & 1);
    const std::uint64_t fq = std::uint64_t{0} - static_cast<std::uint64_t>(b_[x] & 1);
    for (std::size_t w = 0; w < words; ++w)
      words_[(leaves + i) * words + w] = (p[w] ^ fp) & (q[w] ^ fq);
  }
  return words;
}

// Rebuilds a gate from a reconvergent cut, as a factored sum of products.
bool Rewriter::refactor(int k, const Options& options, std::mt19937_64& rng) {
  using namespace refactor_detail;
  open_cut(k, static_cast<std::size_t>(std::min<int>(options.leaves, kMaxLeaves)));
  const auto leaves = static_cast<unsigned>(cut_.size());
  steps_ += 10 * cone_.size() * leaves;
  const auto clean = [&] {
    for (int x : cone_) where_[x] = -1;
    for (int x : cut_) where_[x] = -1;
  };
  for (int x : cut_) ++refs_[x];
  ++stamp_;
  const int saved = leaves < 3 ? 0 : release(k);
  const auto done = [&] {
    if (leaves >= 3) restore(k);
    for (int x : cut_) --refs_[x];
  };
  if (saved < std::max(2, options.least)) {
    done();
    clean();
    return false;
  }
  std::shuffle(cut_.begin(), cut_.end(), rng);
  const std::size_t words = tables(leaves);
  const std::uint64_t* truth = &words_[static_cast<std::size_t>(where_[k]) * words];
  steps_ += cone_.size() * words / 4;
  const unsigned affine = sop::affine_support(truth, leaves);
  std::array<std::uint64_t, kMaxWords> base{};
  const std::uint64_t* reduced = affine_base(truth, leaves, affine, base.data());
  static thread_local sop::FactorScratch<> scratch;

  struct Builder {
    Rewriter& r;
    bool real;
    Lit leaf(unsigned i, bool negated) const {
      return static_cast<Lit>(2 * r.cut_[i] + negated);
    }
    Lit and_lit(Lit x, Lit y) {
      const int p = static_cast<int>(x), q = static_cast<int>(y);
      if (real) return static_cast<Lit>(r.gate(p, q));
      const int lit = r.try_gate(p, q);
      return r.trial_failed_ ? kLitInvalid : static_cast<Lit>(lit);
    }
    std::uint32_t level(Lit x) const {
      return static_cast<std::uint32_t>(r.level(static_cast<int>(x)));
    }
  };
  trial_root_ = k;
  int best = options.least, phase = -1;
  for (int inverted = 0; inverted < 2; ++inverted) {
    trial_levels_.clear();
    trial_failed_ = false;
    trial_cost_ = 0;
    trial_limit_ = saved - best;
    Builder builder{*this, false};
    const Lit lit = factor_truth(reduced, leaves, affine, inverted != 0, builder, scratch);
    steps_ += 20 * scratch.cover.size;
    if (lit == kLitInvalid || trial_failed_ || level(static_cast<int>(lit)) > required_[k])
      continue;
    if (static_cast<int>(lit) >> 1 == k) continue;
    if (phase < 0 || saved - trial_cost_ > best) phase = inverted;
    best = saved - trial_cost_;
  }
  done();
  bool made = false;
  if (phase >= 0) {
    Builder builder{*this, true};
    const Lit lit = factor_truth(reduced, leaves, affine, phase != 0, builder, scratch);
    made = replace(k, static_cast<int>(lit));
  }
  clean();
  return made;
}

// Builds a gate from other signals over a reconvergent cut: from the cut itself, its cone, and the
// gates reached so far whose operands all lie among these. The gates that only k uses do not
// count, as they are what this saves.
bool Rewriter::resubstitute(int k, const Options& options, std::mt19937_64& rng) {
  open_cut(k, static_cast<std::size_t>(std::clamp(options.leaves, 4, 12)));
  const std::size_t leaves = cut_.size(), own = cone_.size();
  steps_ += 20 + own * leaves;
  for (int x : cut_) ++refs_[x];
  ++stamp_;
  const int saved = leaves < 2 ? 0 : release(k);
  int best = std::max(options.least, 0) - 1, ties = 0;
  // A choice: up to three signals, and how they are joined.
  enum Join { kOne, kTwo, kThree, kMixed, kXor };
  struct Choice {
    Join join = kOne;
    int x = 0, y = 0, z = 0;
    bool inverted = false;
  } choice;
  bool chosen = false;
  if (saved >= std::max(1, options.least)) {
    constexpr std::size_t kMost = 100;
    const auto add = [&](int x) {
      for (int at = first_user_[x]; at >= 0; at = users_[at].next) {
        const auto [g, other, next] = users_[at];
        if (where_[other] < 0) continue;  // most of them
        if (where_[g] >= 0 || state_[g] != 1 || level_[g] >= required_[k]) continue;
        if (g == k || other == k) continue;
        if (cone_.size() >= own + kMost) return;
        where_[g] = 0;
        cone_.push_back(g);
      }
    };
    for (std::size_t i = 0; i < leaves; ++i) add(cut_[i]);
    for (std::size_t i = 0; i < cone_.size(); ++i)
      if (cone_[i] != k) add(cone_[i]);
    const std::size_t words = tables(leaves, 4);
    const auto table = [&](int x) {
      return &words_[static_cast<std::size_t>(where_[x]) * words];
    };
    const auto take = [&](int gain, Choice c) {
      if (gain < best || gain < options.least) return;
      if (gain == best && rng() % static_cast<unsigned>(++ties + 1)) return;
      if (gain > best) ties = 0;
      best = gain;
      choice = c;
      chosen = true;
    };
    std::vector<int>& near = stack_;
    near.clear();
    for (int x : cut_)
      if (level_[x] <= required_[k]) near.push_back(x);
    for (int x : cone_)
      if (x != k && mark_[x] != stamp_ && level_[x] <= required_[k]) near.push_back(x);
    const std::uint64_t* f = table(k);
    for (int x : near) {
      const std::uint64_t* t = table(x);
      const std::uint64_t flip = (t[0] ^ f[0]) & 1 ? ~std::uint64_t{0} : 0;
      if (none(words, [&](std::size_t w) { return four(t + w) ^ four(f + w) ^ flip; }))
        take(saved, {kOne, 2 * x + (flip != 0)});
    }
    std::uint64_t pairs = near.size();
    const int late = required_[k];
    const auto early = [&](int lit, int gates) { return level_[lit >> 1] <= late - gates; };
    const bool two = options.added >= 1 && saved - 1 >= std::max(best, options.least);
    // The signals that cover the gate, and those that cover its complement.
    for (auto& side : covers_) side.clear();
    if (two)
      for (int x : near) {
        if (!early(2 * x, 1)) continue;
        const std::uint64_t* t = table(x);
        for (int phase = 0; phase < 2; ++phase) {
          const std::uint64_t other = std::uint64_t{0} - static_cast<std::uint64_t>(phase);
          const auto outside = [&](std::uint64_t flip) {
            return none(words, [&](std::size_t w) {
              return (four(f + w) ^ other) & ~(four(t + w) ^ flip);
            });
          };
          if (outside(0)) covers_[static_cast<std::size_t>(phase)].push_back({2 * x, t, 0});
          if (outside(~std::uint64_t{0}))
            covers_[static_cast<std::size_t>(phase)].push_back({2 * x + 1, t, ~std::uint64_t{0}});
        }
      }
    for (int phase = 0; two && phase < 2; ++phase) {
      // The gate or its complement as a conjunction: each operand covers it.
      const std::vector<Side>& sides = covers_[static_cast<std::size_t>(phase)];
      if (sides.empty()) continue;
      target_.resize(words);
      for (std::size_t w = 0; w < words; ++w) target_[w] = phase ? ~f[w] : f[w];
      const auto rest = [&](const Side& c) {  // what a partner must keep out
        rest_.resize(words);
        for (std::size_t w = 0; w < words; ++w) rest_[w] = (c.table[w] ^ c.flip) & ~target_[w];
      };
      for (std::size_t i = 0; i < sides.size(); ++i) {
        rest(sides[i]);
        for (std::size_t j = i + 1; j < sides.size(); ++j) {
          const Side& d = sides[j];
          if (none(words, [&](std::size_t w) {
                return (four(d.table + w) ^ d.flip) & four(&rest_[w]);
              }))
            take(saved - 1, {kTwo, sides[i].lit, d.lit, 0, phase != 0});
        }
        pairs += sides.size() - i;
      }
      if (options.added < 2 || saved - 2 < std::max(best, options.least)) continue;
      const std::uint64_t cap = pairs + 10000;
      for (std::size_t i = 0; i < sides.size() && pairs < cap; ++i) {
        rest(sides[i]);
        for (std::size_t j = i + 1; j < sides.size(); ++j)
          for (std::size_t l = j + 1; l < sides.size() && pairs < cap; ++l, ++pairs) {
            const Side &d = sides[j], &e = sides[l];
            if (none(words,
                     [&](std::size_t w) {
                       return (four(d.table + w) ^ d.flip) & (four(e.table + w) ^ e.flip) &
                              four(&rest_[w]);
                     }) &&
                early(e.lit, 2) + early(d.lit, 2) + early(sides[i].lit, 2) >= 2)
              take(saved - 2, {kThree, sides[i].lit, d.lit, e.lit, phase != 0});
          }
        // A disjunction as the partner: both parts avoid the rest, together they cover the gate.
        parts_.clear();
        for (int x : near) {
          const std::uint64_t* t = table(x);
          for (int inverted = 0; inverted < 2; ++inverted) {
            const std::uint64_t flip = inverted ? ~std::uint64_t{0} : 0;
            if (none(words,
                     [&](std::size_t w) { return (four(t + w) ^ flip) & four(&rest_[w]); }) &&
                early(2 * x, 2))
              parts_.push_back({2 * x + inverted, t, flip});
          }
        }
        pairs += near.size();
        for (std::size_t j = 0; j < parts_.size(); ++j)
          for (std::size_t l = j + 1; l < parts_.size() && pairs < cap; ++l, ++pairs) {
            const Side &d = parts_[j], &e = parts_[l];
            if (none(words, [&](std::size_t w) {
                  return four(&target_[w]) & ~(four(d.table + w) ^ d.flip) &
                         ~(four(e.table + w) ^ e.flip);
                }))
              take(saved - 2, {kMixed, sides[i].lit, d.lit, e.lit, phase != 0});
          }
      }
    }
    if (options.added >= 3 && saved - 3 >= std::max(best, options.least)) {
      // Pairs whose first words differ like that of the gate; of a table and its complement the
      // one that is 0 on the first pattern counts.
      const auto even = [](std::uint64_t t) { return t ^ (std::uint64_t{0} - (t & 1)); };
      const std::size_t n = near.size();
      rest_.assign(n + 3, 0);
      for (std::size_t i = 0; i < n; ++i) rest_[i] = even(table(near[i])[0]);
      for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t need = rest_[i] ^ even(f[0]);
        const std::uint64_t* t = table(near[i]);
        for (std::size_t from = i + 1; from < n; from += 4) {
          const Four differs = four(&rest_[from]) ^ need;
#ifdef __AVX2__
          const __m256i same =
              _mm256_cmpeq_epi64(reinterpret_cast<__m256i>(differs), _mm256_setzero_si256());
          if (_mm256_testz_si256(same, same)) continue;
#endif
          for (std::size_t j = from; j < std::min(n, from + 4); ++j) {
            if (differs[j - from]) continue;
            const std::uint64_t* u = table(near[j]);
            const std::uint64_t flip = (t[0] ^ u[0] ^ f[0]) & 1 ? ~std::uint64_t{0} : 0;
            if (none(words,
                     [&](std::size_t w) {
                       return four(t + w) ^ four(u + w) ^ four(f + w) ^ flip;
                     }) &&
                early(2 * near[i], 2) && early(2 * near[j], 2))
              take(saved - 3, {kXor, 2 * near[i], 2 * near[j], 0, flip != 0});
          }
        }
      }
      pairs += n * (n - std::min<std::size_t>(n, 1)) / 2;
    }
    const std::size_t distinct = leaves <= 6 ? 1 : std::size_t{1} << (leaves - 6);
    steps_ += pairs / 4 + near.size() * (4 + distinct / 2);
  }
  if (leaves >= 2) restore(k);
  for (int x : cut_) --refs_[x];
  for (int x : cone_) where_[x] = -1;
  for (int x : cut_) where_[x] = -1;
  if (!chosen) return false;
  int lit = choice.x;
  const auto late_last = [&] {  // the latest operand enters at the top
    if (level_[choice.x >> 1] < level_[choice.y >> 1]) std::swap(choice.x, choice.y);
    if (level_[choice.x >> 1] < level_[choice.z >> 1]) std::swap(choice.x, choice.z);
  };
  // An inner gate must not be the replaced one.
  const auto meets = [&](int x, int y) { return find(x, y) == k; };
  switch (choice.join) {
    case kOne: break;
    case kTwo: lit = gate(choice.x, choice.y); break;
    case kThree:
      late_last();
      if (meets(choice.y, choice.z)) return false;
      lit = gate(choice.x, gate(choice.y, choice.z));
      break;
    case kMixed:
      if (meets(choice.y ^ 1, choice.z ^ 1)) return false;
      lit = gate(choice.x, gate(choice.y ^ 1, choice.z ^ 1) ^ 1);
      break;
    case kXor: {
      if (meets(choice.x, choice.y ^ 1) || meets(choice.x ^ 1, choice.y)) return false;
      const int p = gate(choice.x, choice.y ^ 1), q = gate(choice.x ^ 1, choice.y);
      lit = gate(p ^ 1, q ^ 1) ^ 1;
      break;
    }
  }
  return replace(k, lit ^ static_cast<int>(choice.inverted));
}

Aig Rewriter::run(const Aig& net, int depth, const Options& options, std::mt19937_64& rng,
                  std::uint64_t& work) {
  options.stop.check();
  const auto n = static_cast<std::size_t>(net.num_nodes());
  inputs_ = static_cast<int>(net.num_pis);
  stride_ = options.leaves > 4 || options.added >= 0 ? 1 : options.cuts + 1;
  a_.assign(net.fanin0.begin(), net.fanin0.end());
  b_.assign(net.fanin1.begin(), net.fanin1.end());
  level_.assign(n, 0);
  refs_.assign(n, 0);
  required_.assign(n, INT_MAX);
  moved_.assign(n, -1);
  state_.assign(n, 0);
  mark_.assign(n, 0);
  stamp_ = 0;
  kept_.assign(n, 0);
  cuts_.assign(n * static_cast<std::size_t>(stride_), Cut{});
  where_.assign(n, -1);
  users_.clear();
  first_user_.assign(options.added >= 0 ? n : 0, -1);
  steps_ = 0;
  std::size_t size = 1 << 10;
  while (size < 8 * n) size *= 2;
  table_.assign(size, kEmpty);
  taken_ = 0;
  std::vector<int> order;
  for (std::size_t k = 0; k < n; ++k) {
    if (k <= net.num_pis) {
      state_[k] = 1;
      Cut& c = cuts_[k * static_cast<std::size_t>(stride_)];
      if (k > 0) {
        c.size = 1;
        c.leaf[0] = static_cast<int>(k);
        c.table = rwr::kVarTruth[0];
        c.signature = 1u << (k & 31);
      }
      kept_[k] = 1;
      continue;
    }
    if (a_[k] > b_[k]) std::swap(a_[k], b_[k]);
    level_[k] = 1 + std::max(level_[a_[k] >> 1], level_[b_[k] >> 1]);
    ++refs_[a_[k] >> 1];
    ++refs_[b_[k] >> 1];
    order.push_back(static_cast<int>(k));
  }
  int latest = depth;
  for (Lit x : net.pos) {
    ++refs_[lit_id(x)];
    latest = std::max(latest, level_[lit_id(x)]);
  }
  if (options.keep_depth) {
    for (Lit x : net.pos) required_[lit_id(x)] = latest;
    for (std::size_t k = n; k-- > net.first_and();)
      if (required_[k] != INT_MAX)
        for (int x : {a_[k] >> 1, b_[k] >> 1})
          required_[x] = std::min(required_[x], required_[k] - 1);
  }
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return level_[x] < level_[y]; });
  for (int k : order) {
    if ((k & 255) == 0) options.stop.check();
    if (state_[k] == 2 || refs_[k] == 0) {
      if (state_[k] != 2) {  // never used
        for (int y : {a_[k] >> 1, b_[k] >> 1})
          if (--refs_[y] == 0 && y > inputs_ && state_[y] == 1) remove(y);
        state_[k] = 2;
      }
      continue;
    }
    // The counts of moved operands moved with them.
    int x = resolve(a_[k]), y = resolve(b_[k]);
    if (x > y) std::swap(x, y);
    a_[k] = x;
    b_[k] = y;
    level_[k] = 1 + std::max(level_[x >> 1], level_[y >> 1]);
    int same = trivial(x, y);
    if (same < 0)
      if (const int twin = find(x, y); twin >= 0) same = 2 * twin;
    if (same >= 0) {
      state_[k] = 2;
      moved_[k] = same;
      refs_[same >> 1] += refs_[k];
      refs_[k] = 0;
      for (int z : {x >> 1, y >> 1})
        if (--refs_[z] == 0 && z > inputs_) remove(z);
      continue;
    }
    put(k);
    state_[k] = 1;
    if (options.added >= 0) {
      note_users(k);
      resubstitute(k, options, rng);
    } else if (options.leaves > 4) {
      refactor(k, options, rng);
    } else {
      enumerate(k, options.cuts);
      rewrite(k, options, rng);
    }
  }
  // Copy what the outputs need, in topological order.
  Aig result = Aig::with_inputs(net.num_pis);
  std::vector<int> map(a_.size(), -1);
  for (int i = 0; i <= inputs_; ++i) map[i] = 2 * i;
  for (Lit x : net.pos) {
    stack_.assign(1, resolve(static_cast<int>(x)) >> 1);
    while (!stack_.empty()) {
      const int k = stack_.back();
      if (map[k] >= 0) {
        stack_.pop_back();
        continue;
      }
      const int p = a_[k] >> 1, q = b_[k] >> 1;
      if (map[p] >= 0 && map[q] >= 0) {
        const Lit u = static_cast<Lit>(map[p] ^ (a_[k] & 1));
        const Lit v = static_cast<Lit>(map[q] ^ (b_[k] & 1));
        map[k] = static_cast<int>(result.add_and(std::min(u, v), std::max(u, v)));
        stack_.pop_back();
      } else {
        if (map[p] < 0) stack_.push_back(p);
        if (map[q] < 0) stack_.push_back(q);
      }
    }
  }
  for (Lit x : net.pos) {
    const int lit = resolve(static_cast<int>(x));
    result.add_po(static_cast<Lit>(map[lit >> 1] ^ (lit & 1)));
  }
  work += 200 * n + 8 * steps_;
  return result;
}

}  // namespace aig::cpu
