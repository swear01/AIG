#include "search/sweep.hpp"

#ifdef __AVX2__
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

#include "search/engine.hpp"
#include "sop.hpp"

namespace aig::search {
namespace {

using Digest = std::array<Word, 2>;
constexpr std::size_t kLanes = 16;
constexpr std::size_t kPiece = 64;  // words of all tables that are simulated together
static_assert(kPiece % kLanes == 0);
constexpr Word kLow = 0xfe5cd6a5, kHigh = 0x9e3779b1;

// Digest of a table that arrives in pieces, with the first bit normalized to 0. Equal digests are
// taken for equal functions. So both halves of a word are multiplied: a half that is only added
// leaves a change of one bit as it was, and the next word can cancel it.
struct Summary {
  std::array<Word, kLanes> lane;
  Word flip = 0;

  Summary() {
    for (std::size_t i = 0; i < kLanes; ++i) lane[i] = (i + 1) * 0xc2b2ae3d27d4eb4full;
  }
  void add(const Word* t, std::size_t words) {
#ifdef __AVX2__
    // Compilers turn the loop below into full 64-bit products.
    constexpr std::size_t kVectors = kLanes / 4;
    __m256i l[kVectors];
    const __m256i f = _mm256_set1_epi64x(static_cast<long long>(flip));
    const __m256i low = _mm256_set1_epi64x(kLow), high = _mm256_set1_epi64x(kHigh);
    for (std::size_t i = 0; i < kVectors; ++i)
      l[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&lane[4 * i]));
    for (std::size_t w = 0; w < words; w += kLanes)
      for (std::size_t i = 0; i < kVectors; ++i) {
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + w + 4 * i));
        const __m256i v = _mm256_xor_si256(_mm256_xor_si256(l[i], x), f);
        l[i] = _mm256_add_epi64(_mm256_mul_epu32(v, low),
                                _mm256_mul_epu32(_mm256_srli_epi64(v, 32), high));
      }
    for (std::size_t i = 0; i < kVectors; ++i)
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(&lane[4 * i]), l[i]);
#else
    for (std::size_t w = 0; w < words; w += kLanes)
      for (std::size_t i = 0; i < kLanes; ++i) {
        const Word v = lane[i] ^ t[w + i] ^ flip;
        lane[i] = (v & 0xffffffffull) * kLow + (v >> 32) * kHigh;
      }
#endif
  }
  Digest digest() const {
    Digest d{0x9e3779b97f4a7c15ull, 0xd6e8feb86659fd93ull};
    for (Word v : lane) {
      d[0] = (d[0] ^ v) * 0xff51afd7ed558ccdull;
      d[0] ^= d[0] >> 32;
      d[1] = (d[1] + v) * 0xc4ceb9fe1a85ec53ull;
      d[1] ^= d[1] >> 29;
    }
    return d;
  }
};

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

std::vector<int> twins(const Aig& net, const std::vector<NodeId>& order, std::uint64_t& work) {
  const std::size_t n = net.num_nodes(), words = table_words(net.num_pis);
  std::vector<Summary> summary(n);
  std::vector<char> seen(n, 0);
  Simulator(net, order)
      .run(
          [&](NodeId k, const Word* t, std::size_t piece) {
            Summary& s = summary[k];
            if (!seen[k]) s.flip = Word{0} - (t[0] & 1);
            seen[k] = 1;
            s.add(t, piece);
          },
          [](std::size_t, std::size_t) { return true; });
  std::size_t size = 1 << 10;
  while (size < 2 * n) size *= 2;
  std::vector<int> table(size, -1);  // literals of first nodes, positive if the first bit is 0
  std::vector<Digest> digest(n);
  std::vector<int> result(n, -1);
  const auto enter = [&](NodeId k) {
    digest[k] = summary[k].digest();
    const int inverted = static_cast<int>(summary[k].flip & 1);
    std::size_t at = digest[k][0] & (size - 1);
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

Aig sweep(const Aig& net, std::uint64_t& work) {
  const std::size_t n = net.num_nodes();
  const std::vector<NodeId> order = needed_gates(net, true);
  const std::vector<int> twin = twins(net, order, work);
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

}  // namespace aig::search
