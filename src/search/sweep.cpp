#include "search/sweep.hpp"

#include <algorithm>
#include <array>
#include <vector>

#include "search/engine.hpp"
#include "sop.hpp"

namespace aig::search {
namespace {

using Digest = std::array<Word, 2>;

// Table of the conjunction, and its digest with the first bit normalized to 0.
// Equal digests are taken for equal functions. So both halves of a word are multiplied: a half that
// is only added leaves a change of one bit as it was, and the next word can cancel it.
Digest conjunction(const Word* p, Word fp, const Word* q, Word fq, Word* t, std::size_t words) {
  constexpr std::size_t kLanes = 16;
  std::array<Word, kLanes> lane;
  for (std::size_t i = 0; i < kLanes; ++i) lane[i] = (i + 1) * 0xc2b2ae3d27d4eb4full;
  const Word flip = Word{0} - (((p[0] ^ fp) & (q[0] ^ fq)) & 1);
  for (std::size_t w = 0; w < words; w += kLanes)
    for (std::size_t i = 0; i < kLanes; ++i) {
      t[w + i] = (p[w + i] ^ fp) & (q[w + i] ^ fq);
      const Word v = lane[i] ^ t[w + i] ^ flip;
      lane[i] = (v & 0xffffffffull) * 0xfe5cd6a5ull + (v >> 32) * 0x9e3779b1ull;
    }
  Digest d{0x9e3779b97f4a7c15ull, 0xd6e8feb86659fd93ull};
  for (Word v : lane) {
    d[0] = (d[0] ^ v) * 0xff51afd7ed558ccdull;
    d[0] ^= d[0] >> 32;
    d[1] = (d[1] + v) * 0xc4ceb9fe1a85ec53ull;
    d[1] ^= d[1] >> 29;
  }
  return d;
}

}  // namespace

Aig sweep(const Aig& net, std::uint64_t& work) {
  const std::size_t n = net.num_nodes(), words = table_words(net.num_pis);
  std::vector<int> level(n, 0), users(n, 0);
  std::vector<char> needed(n, 0);
  for (Lit x : net.pos) needed[lit_id(x)] = 1;
  for (std::size_t k = n; k-- > net.first_and();)
    if (needed[k]) needed[lit_id(net.fanin0[k])] = needed[lit_id(net.fanin1[k])] = 1;
  std::vector<NodeId> order;
  for (NodeId k = net.first_and(); k < n; ++k) {
    if (!needed[k]) continue;
    const NodeId x = lit_id(net.fanin0[k]), y = lit_id(net.fanin1[k]);
    level[k] = 1 + std::max(level[x], level[y]);
    ++users[x];
    ++users[y];
    order.push_back(k);
  }
  std::stable_sort(order.begin(), order.end(),
                   [&](NodeId x, NodeId y) { return level[x] < level[y]; });

  // Tables are kept while a later gate needs them.
  std::vector<std::vector<Word>> pool;
  std::vector<int> unused, slot(n, -1);
  const auto take = [&] {
    if (unused.empty()) {
      unused.push_back(static_cast<int>(pool.size()));
      pool.emplace_back(words);
    }
    const int s = unused.back();
    unused.pop_back();
    return s;
  };
  std::size_t size = 1 << 10;
  while (size < 2 * n) size *= 2;
  std::vector<int> table(size, -1);  // literals of kept gates, positive if the first bit is 0
  std::vector<Digest> digest(n);
  // Existing literal of this function, or -1 after entering the gate.
  const auto enter = [&](NodeId k, bool inverted) {
    std::size_t at = digest[k][0] & (size - 1);
    for (; table[at] >= 0; at = (at + 1) & (size - 1))
      if (digest[static_cast<std::size_t>(table[at] >> 1)] == digest[k])
        return table[at] ^ static_cast<int>(inverted);
    table[at] = static_cast<int>(2 * k + inverted);
    return -1;
  };
  const std::vector<Word> ones(words, ~Word{0});
  for (NodeId k = 0; k < net.first_and(); ++k) {
    slot[k] = take();
    Word* t = pool[static_cast<std::size_t>(slot[k])].data();
    for (std::size_t w = 0; w < words; ++w)
      t[w] = k == 0 ? 0 : k <= 6 ? kMasks[k - 1] : Word{0} - (w >> (k - 7) & 1);
    const std::vector<Word> same(t, t + words);
    digest[k] = conjunction(same.data(), 0, ones.data(), 0, t, words);
    enter(k, t[0] & 1);
  }
  Aig result = Aig::with_inputs(net.num_pis);
  std::vector<Lit> made(n, 0);
  for (NodeId k = 0; k < net.first_and(); ++k) made[k] = make_lit(k);
  for (NodeId k : order) {
    const Lit x = net.fanin0[k], y = net.fanin1[k];
    const auto kp = lit_id(x), kq = lit_id(y);
    const int s = take();
    const Word* p = pool[static_cast<std::size_t>(slot[kp])].data();
    const Word* q = pool[static_cast<std::size_t>(slot[kq])].data();
    Word* t = pool[static_cast<std::size_t>(s)].data();
    digest[k] = conjunction(p, Word{0} - (x & 1), q, Word{0} - (y & 1), t, words);
    slot[k] = s;
    // Every node keeps its own table, so merged gates need no bookkeeping.
    if (const int same = enter(k, t[0] & 1); same >= 0) {
      made[k] = made[static_cast<std::size_t>(same >> 1)] ^ static_cast<Lit>(same & 1);
    } else {
      const Lit u = made[kp] ^ (x & 1), v = made[kq] ^ (y & 1);
      made[k] = result.add_and(std::min(u, v), std::max(u, v));
    }
    for (NodeId z : {kp, kq})
      if (--users[z] == 0 && z >= net.first_and()) unused.push_back(slot[z]);
  }
  for (Lit x : net.pos) result.add_po(made[lit_id(x)] ^ (x & 1));
  work += order.size() * (100 + words / 2);
  return result;
}

}  // namespace aig::search
