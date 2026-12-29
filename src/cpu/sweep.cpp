#include "cpu/sweep.hpp"

#ifdef __AVX2__
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <random>
#include <stdexcept>
#include <vector>

#include "cpu/nh.hpp"
#include "cpu/sop.hpp"

namespace aig::cpu {

std::size_t table_words(std::uint32_t inputs) {
  return std::max(kLeastSample, inputs > 6 ? std::size_t{1} << (inputs - 6) : 1);
}

namespace detail {
namespace {

// Two NH sums. Independent uniform 32-bit keys at every half-word and in both streams
// would bound collisions of any fixed unequal pair of equal length by 2^-64. Reusing the
// same key at successive pieces would invalidate that bound. Our fixed PRNG stream is
// for reproducibility, not a random-key guarantee or protection against chosen inputs.
constexpr std::size_t kWords = std::size_t{1} << (kMaxInputs - 6);
struct Keys {
  std::array<std::array<Word, kWords>, 2> stream;
  Keys() {
    std::mt19937_64 rng(0x6a09e667f3bcc909ull);
    for (auto& row : stream)
      for (Word& key : row) key = rng();
  }
};
const Keys keys;

}  // namespace

void Summary::add(const Word* t, std::size_t from, std::size_t words) {
  if (from == 0) flip = Word{0} - (t[0] & 1);
#ifdef __AVX2__
  const __m256i mask = _mm256_set1_epi64x(static_cast<long long>(flip));
  __m256i acc[2];
  for (int i = 0; i < 2; ++i)
    acc[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sums[i].data()));
  for (std::size_t w = 0; w < words; w += 4) {
    const auto x =
        _mm256_xor_si256(mask, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + w)));
    for (int i = 0; i < 2; ++i) {
      const auto key =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&keys.stream[i][from + w]));
      const auto v = _mm256_add_epi32(x, key);
      acc[i] = _mm256_add_epi64(acc[i], _mm256_mul_epu32(v, _mm256_srli_epi64(v, 32)));
    }
  }
  for (int i = 0; i < 2; ++i)
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums[i].data()), acc[i]);
#else
  for (std::size_t w = 0; w < words; ++w) {
    const Word x = t[w] ^ flip;
    for (int i = 0; i < 2; ++i) {
      const Word key = keys.stream[i][from + w];
      const auto lo = static_cast<std::uint32_t>(x + key);
      const auto hi = static_cast<std::uint32_t>((x >> 32) + (key >> 32));
      sums[i][w % 4] += Word{lo} * hi;
    }
  }
#endif
}

std::uint64_t first_sum(const Word* t, std::size_t words) {
  const Word flip = Word{0} - (t[0] & 1);
  std::array<Word, 4> sums{};
#ifdef __AVX2__
  const __m256i mask = _mm256_set1_epi64x(static_cast<long long>(flip));
  __m256i acc = _mm256_setzero_si256();
  for (std::size_t w = 0; w < words; w += 4) {
    const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + w));
    const auto key = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&keys.stream[0][w]));
    const auto v = _mm256_add_epi32(_mm256_xor_si256(mask, x), key);
    acc = _mm256_add_epi64(acc, _mm256_mul_epu32(v, _mm256_srli_epi64(v, 32)));
  }
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums.data()), acc);
#else
  for (std::size_t w = 0; w < words; ++w) {
    const Word x = t[w] ^ flip, key = keys.stream[0][w];
    sums[w % 4] += Word{static_cast<std::uint32_t>(x + key)} *
                   static_cast<std::uint32_t>((x >> 32) + (key >> 32));
  }
#endif
  return sums[0] + sums[1] + sums[2] + sums[3];
}

Summary::Digest Summary::digest() const {
  Digest result{};
  for (int i = 0; i < 2; ++i)
    for (Word x : sums[i]) result[i] += x;
  return result;
}

}  // namespace detail

namespace {

using detail::Summary;
using Digest = Summary::Digest;
constexpr std::size_t kPiece = 64;
static_assert(kPiece % 4 == 0 && kLeastSample % 4 == 0);

// Simulates gates on all inputs, one piece of the tables after the other. The memory of a gate is
// reused once no later gate reads it, so a piece of a large circuit fits into a cache.
class Simulator {
 public:
  // `order` lists the gates, operands first. The outputs stay readable to the end of a piece.
  Simulator(const Aig& net, const std::vector<NodeId>& order)
      : net_(net), words_(table_words(net.num_pis)) {
    const std::size_t n = net.num_nodes();
    std::vector<int> users(n, 0);
    for (NodeId k : order) {
      ++users[lit_id(net.fanin0[k])];
      ++users[lit_id(net.fanin1[k])];
    }
    for (Lit x : net.pos) ++users[lit_id(x)];
    slot_.assign(n, -1);
    int rows = 0;
    for (NodeId k = 0; k < net.first_and(); ++k) slot_[k] = rows++;
    std::vector<int> unused;
    steps_.reserve(order.size());
    for (NodeId k : order) {
      const Lit x = net.fanin0[k], y = net.fanin1[k];
      if (unused.empty()) unused.push_back(rows++);
      slot_[k] = unused.back();
      unused.pop_back();
      steps_.push_back({k, slot_[k], slot_[lit_id(x)], slot_[lit_id(y)], Word{0} - (x & 1),
                        Word{0} - (y & 1)});
      for (NodeId z : {lit_id(x), lit_id(y)})
        if (--users[z] == 0 && z >= net.first_and()) unused.push_back(slot_[z]);
    }
    values_.resize(static_cast<std::size_t>(rows) * kPiece);
  }
  // Calls gate(k, table piece) for every gate and piece, and end(first word, words) after each
  // piece until it returns false.
  template <class Gate, class End>
  void run(Gate gate, End end) {
    const std::size_t piece = std::min(words_, kPiece);
    for (std::size_t from = 0; from < words_; from += piece) {
      for (NodeId k = 0; k < net_.first_and(); ++k) {
        Word* t = row(slot_[k]);
        for (std::size_t w = 0; w < piece; ++w)
          t[w] = k == 0 ? 0 : k <= 6 ? kMasks[k - 1] : Word{0} - ((from + w) >> (k - 7) & 1);
        gate(k, t, piece);
      }
      for (const Step& s : steps_) {
        const Word *p = row(s.x), *q = row(s.y);
        Word* t = row(s.to);
        const Word fx = s.fx, fy = s.fy;
        for (std::size_t w = 0; w < piece; ++w) t[w] = (p[w] ^ fx) & (q[w] ^ fy);
        gate(s.node, t, piece);
      }
      if (!end(from, piece)) return;
    }
  }
  const Word* table(NodeId k) { return row(slot_[k]); }

 private:
  struct Step {
    NodeId node;
    int to, x, y;
    Word fx, fy;
  };
  Word* row(int s) { return values_.data() + static_cast<std::size_t>(s) * kPiece; }

  const Aig& net_;
  std::size_t words_;
  std::vector<int> slot_;
  std::vector<Step> steps_;
  std::vector<Word> values_;
};

}  // namespace

std::vector<NodeId> needed_gates(const Aig& net, bool by_level) {
  const std::size_t n = net.num_nodes();
  std::vector<int> level(n, 0);
  std::vector<char> needed(n, 0);
  for (Lit x : net.pos) needed[lit_id(x)] = 1;
  for (std::size_t k = n; k-- > net.first_and();)
    if (needed[k]) needed[lit_id(net.fanin0[k])] = needed[lit_id(net.fanin1[k])] = 1;
  std::vector<NodeId> order;
  for (NodeId k = net.first_and(); k < n; ++k) {
    if (!needed[k]) continue;
    level[k] = 1 + std::max(level[lit_id(net.fanin0[k])], level[lit_id(net.fanin1[k])]);
    order.push_back(k);
  }
  if (by_level)
    std::stable_sort(order.begin(), order.end(),
                     [&](NodeId x, NodeId y) { return level[x] < level[y]; });
  return order;
}

std::vector<int> twins(const Aig& net, const std::vector<NodeId>& order,
                       std::uint64_t& work, const Stop& stop) {
  stop.check();
  if (net.num_pis > kMaxInputs) throw std::invalid_argument("too many inputs");
  const std::size_t n = net.num_nodes(), words = table_words(net.num_pis);
  std::vector<Summary> summary(n);
  std::size_t from = 0;
  Simulator(net, order)
      .run(
          [&](NodeId k, const Word* t, std::size_t piece) {
            if ((k & 1023) == 0) stop.check();
            summary[k].add(t, from, piece);
          },
          [&](std::size_t, std::size_t piece) {
            from += piece;
            return true;
          });
  std::size_t size = 1 << 10;
  while (size < 2 * n) size *= 2;
  std::vector<int> table(size, -1);  // literals of first nodes, positive if the first bit is 0
  std::vector<Digest> digest(n);
  std::vector<int> result(n, -1);
  const auto enter = [&](NodeId k) {
    digest[k] = summary[k].digest();
    const int inverted = static_cast<int>(summary[k].flip & 1);
    std::size_t at = (digest[k][0] ^ (digest[k][0] >> 32)) & (size - 1);
    for (; table[at] >= 0; at = (at + 1) & (size - 1))
      if (digest[static_cast<std::size_t>(table[at] >> 1)] == digest[k]) {
        result[k] = table[at] ^ inverted;
        return;
      }
    table[at] = static_cast<int>(2 * k) + inverted;
    result[k] = static_cast<int>(2 * k);
  };
  for (NodeId k = 0; k < net.first_and(); ++k) enter(k);
  for (NodeId k : order) enter(k);
  work += order.size() * (100 + words / 2);
  return result;
}

Aig sweep(const Aig& net, std::uint64_t& work, const Stop& stop) {
  stop.check();
  const std::size_t n = net.num_nodes();
  const std::vector<NodeId> order = needed_gates(net, true);
  const std::vector<int> twin = twins(net, order, work, stop);
  // Gates that only merged gates used are not needed any more.
  std::vector<char> used(n, 0);
  const auto use = [&](Lit x) { used[static_cast<std::size_t>(twin[lit_id(x)] >> 1)] = 1; };
  for (Lit x : net.pos) use(x);
  for (std::size_t i = order.size(); i-- > 0;)
    if (const NodeId k = order[i]; used[k]) {
      use(net.fanin0[k]);
      use(net.fanin1[k]);
    }
  Aig result = Aig::with_inputs(net.num_pis);
  std::vector<Lit> made(n, 0);
  for (NodeId k = 0; k < net.first_and(); ++k) made[k] = make_lit(k);
  const auto literal = [&](Lit x) {
    const auto same = static_cast<Lit>(twin[lit_id(x)]);
    return made[lit_id(same)] ^ (same & 1) ^ (x & 1);
  };
  for (NodeId k : order) {
    if (!used[k]) continue;
    const Lit u = literal(net.fanin0[k]), v = literal(net.fanin1[k]);
    made[k] = result.add_and(std::min(u, v), std::max(u, v));
  }
  for (Lit x : net.pos) result.add_po(literal(x));
  return result;
}

std::vector<Word> outputs(const Aig& net) {
  if (net.num_pis > kMaxInputs) throw std::invalid_argument("too many inputs");
  const std::size_t words = table_words(net.num_pis);
  std::vector<Word> result(net.pos.size() * words);
  Simulator sim(net, needed_gates(net, false));
  sim.run([](NodeId, const Word*, std::size_t) {},
          [&](std::size_t from, std::size_t piece) {
            for (std::size_t o = 0; o < net.pos.size(); ++o) {
              const Word* t = sim.table(lit_id(net.pos[o]));
              const Word flip = Word{0} - (net.pos[o] & 1);
              for (std::size_t w = 0; w < piece; ++w) result[o * words + from + w] = t[w] ^ flip;
            }
            return true;
          });
  return result;
}

bool computes(const Aig& net, const std::vector<Word>& tables, std::uint64_t& work) {
  const std::size_t words = table_words(net.num_pis);
  if (tables.size() != net.pos.size() * words) return false;
  const std::vector<NodeId> order = needed_gates(net, false);
  work += order.size() * (50 + words / 5);
  Word wrong = 0;
  Simulator sim(net, order);
  sim.run([](NodeId, const Word*, std::size_t) {},
          [&](std::size_t from, std::size_t piece) {
            for (std::size_t o = 0; o < net.pos.size(); ++o) {
              const Word* t = sim.table(lit_id(net.pos[o]));
              const Word flip = Word{0} - (net.pos[o] & 1);
              for (std::size_t w = 0; w < piece; ++w)
                wrong |= t[w] ^ flip ^ tables[o * words + from + w];
            }
            return wrong == 0;
          });
  return wrong == 0;
}

}  // namespace aig::cpu
