// `rewire`: windowed RAR. The host cuts the graph into disjoint convex windows and merges
// each into multi-input ANDs (supernodes); a tile of 4 to 32 lanes runs one window's move
// loop on the device; the host rebuilds the windows as AND trees and strashes the result.
#include "gpu/rewire.hpp"

#include <algorithm>
#include <bit>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <thread>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <utility>

#include <cuda_runtime.h>

#include "aig/canon.hpp"
#include "fraig_sat.hpp"  // available_cpus
#include "internal.cuh"

namespace aig::gpu {
namespace {

using Clock = std::chrono::steady_clock;
std::uint64_t ns_since(Clock::time_point t) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count());
}

constexpr unsigned kLanes = 32;
constexpr unsigned kWarpsPerBlock = 4;
constexpr unsigned kThreads = kLanes * kWarpsPerBlock;

// Tile width for one window. Measured on an RTX 4090 (kernel time, same AIG bytes at every
// width). Few windows stay wide: K=11 on b17 wants 32 lanes, K=6 on b17 wants 16. Many
// windows shrink to about a quarter of the truth-table words, and never below 4: K=11 on
// netcard wants 8, K=8 and K=6 want 4. One lane was slower than 4.
inline unsigned rewire_tile(unsigned words, std::size_t instances) {
  if (instances < 32768) return std::min(32u, std::max(words, 16u));
  return std::max(4u, words / 4);
}
constexpr unsigned kMaxSn = kRewireMaxWindow;  // supernodes per window
// Added fanins fill only the unused slots of the original list.
constexpr unsigned kMaxList = kRewireMaxFanins;
static_assert(kMaxList < 32);  // one bit per fanin
constexpr unsigned kMinK = 6;
constexpr unsigned kMaxExpand = 512;  // leaf cap while a cone expands towards the primary inputs

// ------------------------------------------------------------------------------------
// Host: windows
// ------------------------------------------------------------------------------------

// One window. Reference u of a fanin is a leaf (u < k) or supernode u - k; a literal is
// (u << 1) | complement.
struct Window {
  std::vector<NodeId> leaves;  // the real leaves; the device pads k up to kMinK
  std::vector<NodeId> roots;   // supernode roots, ascending
  std::vector<std::uint8_t> m, out;
  std::vector<std::uint16_t> fan;  // roots.size() * fanins
  std::vector<std::uint32_t> req, leaflev;
  std::uint32_t ands = 0;
};

struct GraphInfo {
  const Aig& g;
  std::vector<std::uint32_t> fc;  // references: AND fanins and POs
  std::vector<std::uint32_t> begin, fanout;
  std::vector<std::uint32_t> lev;

  explicit GraphInfo(const Aig& graph) : g(graph) {
    const auto n = g.num_nodes();
    fc.assign(n, 0);
    begin.assign(n + 1, 0);
    for (NodeId x = g.first_and(); x < n; ++x) {
      for (const Lit l : {g.fanin0[x], g.fanin1[x]}) {
        ++fc[lit_id(l)];
        ++begin[lit_id(l) + 1];
      }
    }
    for (const Lit l : g.pos) ++fc[lit_id(l)];
    for (NodeId x = 0; x < n; ++x) begin[x + 1] += begin[x];
    fanout.resize(begin[n]);
    auto cursor = begin;
    for (NodeId x = g.first_and(); x < n; ++x) {
      for (const Lit l : {g.fanin0[x], g.fanin1[x]}) fanout[cursor[lit_id(l)]++] = x;
    }
    lev = compute_levels(g);
  }
};

// A fixed set of worker threads for the host stages of a rewire command. run(n, grain, body)
// calls body(i, t) for every i in [0, n), t being the index of the calling thread; chunks of
// `grain` indices are handed out dynamically. Small jobs run on the caller alone.
class Pool {
 public:
  explicit Pool(unsigned threads) : threads_(std::max(1u, threads)) {
    for (unsigned t = 1; t < threads_; ++t) workers_.emplace_back([this, t] { loop(t); });
  }
  ~Pool() {
    {
      std::lock_guard lock(mu_);
      stop_ = true;
    }
    wake_.notify_all();
    for (auto& w : workers_) w.join();
  }
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;

  unsigned threads() const { return threads_; }

  template <class Body>
  void run(std::size_t n, std::size_t grain, Body&& body) {
    if (threads_ == 1 || n <= grain) {
      for (std::size_t i = 0; i < n; ++i) body(i, 0u);
      return;
    }
    std::function<void(std::size_t, unsigned)> f = std::ref(body);
    {
      std::lock_guard lock(mu_);
      job_ = &f;
      n_ = n;
      grain_ = grain;
      next_.store(0, std::memory_order_relaxed);
      busy_ = threads_ - 1;
      ++generation_;
    }
    wake_.notify_all();
    work(0);
    std::unique_lock lock(mu_);
    done_.wait(lock, [&] { return busy_ == 0; });
    job_ = nullptr;
  }

 private:
  void work(unsigned t) {
    for (std::size_t b; (b = next_.fetch_add(grain_, std::memory_order_relaxed)) < n_;)
      for (std::size_t i = b, e = std::min(n_, b + grain_); i < e; ++i) (*job_)(i, t);
  }
  void loop(unsigned t) {
    std::uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock lock(mu_);
        wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
      }
      work(t);
      {
        std::lock_guard lock(mu_);
        if (--busy_ == 0) done_.notify_one();
      }
    }
  }

  unsigned threads_;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable wake_, done_;
  std::function<void(std::size_t, unsigned)>* job_ = nullptr;
  std::size_t n_ = 0, grain_ = 1;
  std::atomic<std::size_t> next_{0};
  unsigned busy_ = 0;
  std::uint64_t generation_ = 0;
  bool stop_ = false;
};

// Grows one window from a root against a claimed set. Each thread has its own grower: a tag
// per graph node (the window count and an index) points into the entries of the nodes the
// current window touched.
class Grower {
 public:
  explicit Grower(const RewireOptions& o) : o_(o) {
    entries_.reserve(std::size_t{o.window} + kMaxExpand + 64);
    roots_.reserve(o.window);
    pool_.reserve(static_cast<std::size_t>(o.window) * o.fanins);
    span_.reserve(o.window + 1);
  }

  // The window rooted at `root`, if any, and in `ids` the ANDs it claims. When `reads` is
  // given, it receives every node whose claim the growth read while it was unclaimed: the
  // result stays the same as long as none of them is claimed.
  // Each round's graph. Tags of an earlier graph carry an older epoch, so they read as absent.
  void use(const GraphInfo& info) {
    info_ = &info;
    if (tag_.size() < info.g.num_nodes()) tag_.resize(info.g.num_nodes(), 0);
  }

  std::optional<Window> grow(NodeId root, const std::vector<char>& claimed,
                             std::vector<NodeId>& ids, std::vector<NodeId>* reads) {
    const auto& g = info_->g;
    const NodeId fa = g.first_and();
    const unsigned cap = o_.window, k_max = o_.leaves;
    if (++epoch_ == (1u << kEpochBits)) {
      std::fill(tag_.begin(), tag_.end(), 0u);
      epoch_ = 1;
    }
    entries_.clear();
    ids.clear();
    leaves_.clear();
    if (reads) reads->clear();
    // Reads claimed[x]; a node in the table is recorded once.
    const auto is_claimed = [&](NodeId x, Entry* e) {
      if (claimed[x]) return true;
      if (reads && (!e || !e->read)) {
        reads->push_back(x);
        if (e) e->read = true;
      }
      return false;
    };
    const auto add_i = [&](NodeId x) {
      ids.push_back(x);
      Entry& e = at(x);
      e.in_i = e.in_il = true;
    };
    const auto add_l = [&](NodeId x) {
      Entry& e = at(x);
      if (!e.in_il) {
        leaves_.push_back(x);
        e.in_il = true;
      }
    };
    const auto in_il = [&](NodeId x) { const Entry* e = find(x); return e && e->in_il; };
    const auto in_i = [&](NodeId x) { const Entry* e = find(x); return e && e->in_i; };
    const NodeId a0 = lit_id(g.fanin0[root]), a1 = lit_id(g.fanin1[root]);
    if (a0 == 0 || a1 == 0) return std::nullopt;
    add_i(root);
    add_l(a0);
    add_l(a1);
    // Expand the cut: take the leaf that adds the fewest new leaves.
    // When every primary input fits in a window, a cone may pass through wider cuts on its way
    // down to them: this is the global case, where the leaves are the inputs themselves.
    const bool global = g.num_pis <= k_max;
    const unsigned expand_limit = global ? kMaxExpand : k_max;
    const unsigned grow_cap = global ? cap : std::max(2u, cap * 3 / 4);
    while (ids.size() < grow_cap) {
      int best = -1;
      int best_cost = 1 << 20;
      std::uint32_t best_lev = 0;
      for (std::size_t i = 0; i < leaves_.size(); ++i) {
        const NodeId x = leaves_[i];
        if (x < fa) continue;
        const NodeId a = lit_id(g.fanin0[x]), b = lit_id(g.fanin1[x]);
        if (a == 0 || b == 0) continue;
        const int cost = !in_il(a) + (!in_il(b) && b != a) - 1;
        if (static_cast<int>(leaves_.size()) + cost > static_cast<int>(expand_limit)) continue;
        // The claim is read last, only for a leaf that would become the best.
        if ((cost < best_cost || (cost == best_cost && info_->lev[x] > best_lev)) &&
            !is_claimed(x, &at(x))) {
          best = static_cast<int>(i);
          best_cost = cost;
          best_lev = info_->lev[x];
        }
      }
      if (best < 0) break;
      const NodeId x = leaves_[best];
      leaves_[best] = leaves_.back();
      leaves_.pop_back();
      ids.push_back(x);
      at(x).in_i = true;
      add_l(lit_id(g.fanin0[x]));
      add_l(lit_id(g.fanin1[x]));
    }
    // Fanout closure: a node whose fanins are all in the window joins it.
    queue_.assign(ids.begin(), ids.end());
    queue_.insert(queue_.end(), leaves_.begin(), leaves_.end());
    for (std::size_t qi = 0; qi < queue_.size(); ++qi) {
      if (ids.size() >= cap) break;
      const NodeId x = queue_[qi];
      if (info_->begin[x + 1] - info_->begin[x] > 32) continue;
      for (auto e = info_->begin[x]; e < info_->begin[x + 1]; ++e) {
        const NodeId f = info_->fanout[e];
        if (ids.size() >= cap) break;
        Entry* fe = find(f);
        if (fe && fe->in_i) continue;
        const NodeId a = lit_id(g.fanin0[f]), b = lit_id(g.fanin1[f]);
        if (a == 0 || b == 0 || !in_il(a) || !in_il(b) || is_claimed(f, fe)) continue;
        add_i(f);
        queue_.push_back(f);
      }
    }
    if (ids.size() < 3) return std::nullopt;

    // Leaves: fanins of window nodes outside it.
    Window w;
    for (const NodeId x : ids) {
      for (const NodeId a : {lit_id(g.fanin0[x]), lit_id(g.fanin1[x])}) {
        Entry* e = find(a);
        if (!e || !e->in_i) {
          if (std::find(w.leaves.begin(), w.leaves.end(), a) == w.leaves.end()) w.leaves.push_back(a);
        } else {
          ++e->inref;
        }
      }
    }
    if (w.leaves.size() > k_max) return std::nullopt;
    std::sort(w.leaves.begin(), w.leaves.end());
    const unsigned k = std::max<unsigned>(kMinK, static_cast<unsigned>(w.leaves.size()));
    const auto leaf_index = [&](NodeId a) {
      return static_cast<unsigned>(std::find(w.leaves.begin(), w.leaves.end(), a) - w.leaves.begin());
    };

    // Supernodes: from the highest node down, absorb a single-fanout child through a
    // plain edge while the fanin limit allows. Each root is appended in descending order,
    // so the ascending index is the reverse walk. The literal pool is reused across
    // windows; one stack buffer replaces a vector per supernode.
    std::sort(ids.begin(), ids.end(), std::greater<>());
    roots_.clear();
    pool_.clear();
    span_.clear();
    span_.push_back(0);
    for (const NodeId x : ids) {
      if (find(x)->absorbed) continue;
      Lit lits[kRewireMaxFanins];
      unsigned nlit = 2;
      lits[0] = g.fanin0[x];
      lits[1] = g.fanin1[x];
      for (bool again = true; again;) {
        again = false;
        for (unsigned i = 0; i < nlit && !again; ++i) {
          const NodeId c = lit_id(lits[i]);
          if ((lits[i] & 1u) || !in_i(c) || info_->fc[c] != 1 || nlit + 1 > o_.fanins) continue;
          lits[i] = g.fanin0[c];
          lits[nlit++] = g.fanin1[c];
          find(c)->absorbed = true;
          again = true;
        }
      }
      std::sort(lits, lits + nlit);
      nlit = static_cast<unsigned>(std::unique(lits, lits + nlit) - lits);
      roots_.push_back(x);
      pool_.insert(pool_.end(), lits, lits + nlit);
      span_.push_back(static_cast<unsigned>(pool_.size()));
    }
    const unsigned ns = static_cast<unsigned>(roots_.size());
    if (ns < 2) return std::nullopt;
    for (unsigned s = 0; s < ns; ++s) find(roots_[ns - 1u - s])->sn = s;
    const unsigned fanins = o_.fanins;
    w.m.resize(ns);
    w.out.resize(ns);
    w.req.resize(ns);
    w.fan.assign(static_cast<std::size_t>(ns) * fanins, 0);
    w.roots.resize(ns);
    for (unsigned s = 0; s < ns; ++s) {
      const unsigned src = ns - 1u - s;
      const NodeId x = roots_[src];
      const Lit* lits = pool_.data() + span_[src];
      const unsigned nlit = span_[src + 1] - span_[src];
      w.roots[s] = x;
      w.m[s] = static_cast<std::uint8_t>(nlit);
      w.out[s] = info_->fc[x] != find(x)->inref;
      w.req[s] = info_->lev[x];
      for (unsigned e = 0; e < nlit; ++e) {
        const NodeId c = lit_id(lits[e]);
        const Entry* ce = find(c);
        const unsigned u = ce && ce->in_i ? k + ce->sn : leaf_index(c);
        w.fan[s * fanins + e] = static_cast<std::uint16_t>((u << 1) | (lits[e] & 1u));
      }
    }
    for (const NodeId l : w.leaves) w.leaflev.push_back(info_->lev[l]);
    w.ands = static_cast<std::uint32_t>(ids.size());
    return w;
  }

 private:
  struct Entry {
    std::uint32_t inref = 0, sn = 0;
    bool in_i = false, in_il = false, absorbed = false, read = false;
  };
  // A tag is epoch << kIndexBits | entry; epoch 0 is never current.
  static constexpr unsigned kIndexBits = 12, kEpochBits = 32 - kIndexBits;
  static_assert(kRewireMaxWindow + kMaxExpand + 64 < (1u << kIndexBits));
  Entry* find(NodeId x) {
    const std::uint32_t t = tag_[x];
    return t >> kIndexBits == epoch_ ? &entries_[t & ((1u << kIndexBits) - 1)] : nullptr;
  }
  Entry& at(NodeId x) {
    if (Entry* e = find(x)) return *e;
    tag_[x] = (epoch_ << kIndexBits) | static_cast<std::uint32_t>(entries_.size());
    return entries_.emplace_back();
  }

  const GraphInfo* info_ = nullptr;
  const RewireOptions& o_;
  std::vector<std::uint32_t> tag_;
  std::vector<Entry> entries_;
  std::uint32_t epoch_ = 0;
  std::vector<NodeId> leaves_, queue_;
  std::vector<NodeId> roots_;
  std::vector<Lit> pool_;
  std::vector<unsigned> span_;
};

// Picks disjoint windows greedily, highest roots first. Roots go in batches: the batch's
// unclaimed roots grow in parallel against the claims so far, then commit in root order. A
// root claimed by an earlier window of the batch is skipped; a window whose growth read a
// node that an earlier window of the batch claimed is grown again, at its turn. The windows
// are therefore those of the sequential greedy order, whatever the batch sizes and the
// thread count. A batch holds about twice the roots the last one committed, so large
// windows, which claim most roots of their batch, waste little growth.
class Selector {
 public:
  static constexpr std::size_t kMaxBatch = 4096;

  Selector(const RewireOptions& o, Pool& pool)
      : o_(o), pool_(pool), threads_(pool.threads()), growers_(threads_) {}

  std::vector<Window> select(const GraphInfo& info, std::uint32_t seed) {
    const auto& g = info.g;
    const NodeId fa = g.first_and();
    const std::size_t n = g.num_nodes();
    // Highest roots first, so a window takes the cone under its root before the nodes below
    // are split into fragments; the jitter moves the window borders from round to round.
    // The sort compares keys only, on (key, node) pairs packed into one word: the same
    // comparisons and moves as sorting the nodes by a key table, without its random reads.
    std::mt19937 rng(seed);
    std::vector<std::uint64_t> packed(g.num_ands());
    for (NodeId x = fa; x < n; ++x)
      packed[x - fa] = (std::uint64_t{info.lev[x] * 4 + rng() % 12} << 32) | x;
    std::sort(packed.begin(), packed.end(),
              [](std::uint64_t a, std::uint64_t b) { return a >> 32 > b >> 32; });
    std::vector<NodeId> order(packed.size());
    for (std::size_t i = 0; i < packed.size(); ++i) order[i] = static_cast<NodeId>(packed[i]);

    std::vector<char> claimed(n, 0);
    std::vector<const GraphInfo*> used(threads_, nullptr);
    std::vector<Window> windows;
    std::vector<NodeId> pending;
    std::vector<std::optional<Window>> grown(kMaxBatch);
    std::vector<std::vector<NodeId>> ids(kMaxBatch), reads(kMaxBatch);
    const std::size_t min_batch = std::min(std::size_t{threads_} * 8, kMaxBatch);
    std::size_t batch = min_batch;
    for (std::size_t next = 0; next < order.size();) {
      pending.clear();
      for (; next < order.size() && pending.size() < batch; ++next)
        if (!claimed[order[next]]) pending.push_back(order[next]);
      const std::size_t np = pending.size();
      pool_.run(np, 8, [&](std::size_t i, unsigned t) {
        grown[i] = grower(t, info, used).grow(pending[i], claimed, ids[i], &reads[i]);
      });
      std::size_t committed = 0;
      for (std::size_t i = 0; i < np; ++i) {
        if (claimed[pending[i]]) continue;
        ++committed;
        bool stale = false;
        for (const NodeId x : reads[i]) stale |= claimed[x] != 0;
        // Every earlier root is committed, so growing again gives the sequential window.
        if (stale) grown[i] = grower(0, info, used).grow(pending[i], claimed, ids[i], nullptr);
        if (!grown[i]) continue;
        for (const NodeId x : ids[i]) claimed[x] = 1;
        windows.push_back(std::move(*grown[i]));
      }
      batch = std::clamp(2 * committed, min_batch, kMaxBatch);
    }
    return windows;
  }

 private:
  // Thread t's grower, set to this round's graph. Each is allocated by its own thread on
  // first use and lives across rounds.
  Grower& grower(unsigned t, const GraphInfo& info, std::vector<const GraphInfo*>& used) {
    if (!growers_[t]) growers_[t] = std::make_unique<Grower>(o_);
    if (used[t] != &info) {
      growers_[t]->use(info);
      used[t] = &info;
    }
    return *growers_[t];
  }

  const RewireOptions& o_;
  Pool& pool_;
  unsigned threads_;
  // Separate allocations: a grower writes its own state on every node it touches.
  std::vector<std::unique_ptr<Grower>> growers_;
};

// ------------------------------------------------------------------------------------
// Device: one tile per window instance
// ------------------------------------------------------------------------------------

// Scratch layout of one instance, bytes from its slot base. It depends on the window's
// padded leaf count and supernode count only, so host and device compute the same one.
struct Layout {
  std::size_t rows, flip, care, tvec, fan, m, alive, fo, arr, ord, ord2, pos, fo2, alive2, arr2,
      dist, stk, nxt, vis, stride;
};

__host__ __device__ Layout make_layout(unsigned leaves, unsigned S, unsigned fanins) {
  const unsigned k = leaves < kMinK ? kMinK : leaves;
  const std::size_t words = std::size_t{1} << (k - kMinK);
  Layout l{};
  std::size_t at = 0;
  const auto take = [&](std::size_t& field, std::size_t bytes) {
    at = (at + 15) / 16 * 16;
    field = at;
    at += bytes;
  };
  const std::size_t nodes = k + S;
  take(l.rows, nodes * words * 8);
  take(l.flip, std::size_t{S} * words * 8);
  take(l.care, words * 8);
  take(l.tvec, words * 8);
  take(l.fan, std::size_t{S} * fanins * 2);
  take(l.m, S);
  take(l.alive, S);
  take(l.fo, std::size_t{S} * 2);
  take(l.arr, std::size_t{S} * 4);
  take(l.ord, std::size_t{S} * 2);
  take(l.ord2, std::size_t{S} * 2);
  take(l.pos, std::size_t{S} * 2);
  take(l.fo2, std::size_t{S} * 2);
  take(l.alive2, S);
  take(l.arr2, std::size_t{S} * 4);
  take(l.dist, nodes * 4);
  take(l.stk, std::size_t{S} * 2);
  take(l.nxt, S);
  take(l.vis, S);
  l.stride = (at + 255) / 256 * 256;
  return l;
}

struct Dev {
  unsigned instances, chains, fanins, adds, locality, moves, patience, slots, seed;
  // Window descriptors, packed: window w owns supernodes soff[w] .. soff[w + 1] (fan holds
  // F entries per supernode) and leaves loff[w] .. loff[w + 1].
  const std::uint8_t* dk;
  const std::uint32_t* soff;
  const std::uint32_t* loff;
  const std::uint8_t* dm;
  const std::uint16_t* dfan;
  const std::uint8_t* dout;
  const std::uint32_t* dreq;
  const std::uint32_t* dlev;
  // Results, packed by instance: chain c of window w starts at supernode soff[w] * C + c * S.
  std::uint8_t* rm;
  std::uint16_t* rfan;
  std::uint8_t* rconst;
  std::uint32_t* racc;
  std::int32_t* rcost;
  // Slot i owns scratch + slot_off[i] .. scratch + slot_off[i + 1] and runs instances
  // i, i + slots, ... (through perm when set); each carves its own layout from the base.
  std::uint8_t* scratch;
  const std::uint64_t* slot_off;
  const std::uint32_t* perm;
  unsigned long long* prof;
};

struct Rng {
  std::uint64_t s;
  __device__ std::uint32_t next() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return static_cast<std::uint32_t>((s * 0x2545F4914F6CDD1Dull) >> 32);
  }
  __device__ std::uint32_t below(std::uint32_t n) {
    return static_cast<std::uint32_t>((static_cast<std::uint64_t>(next()) * n) >> 32);
  }
};

__device__ std::uint64_t var_word(unsigned i, unsigned j) {
  switch (i) {
    case 0: return 0xAAAAAAAAAAAAAAAAull;
    case 1: return 0xCCCCCCCCCCCCCCCCull;
    case 2: return 0xF0F0F0F0F0F0F0F0ull;
    case 3: return 0xFF00FF00FF00FF00ull;
    case 4: return 0xFFFF0000FFFF0000ull;
    case 5: return 0xFFFFFFFF00000000ull;
    default: return ((j >> (i - 6)) & 1u) ? ~0ull : 0ull;
  }
}

// Level of an AND tree over inputs that arrive at v[0..n): merge the two earliest.
__device__ std::uint32_t merge_arrival(std::uint32_t* v, unsigned n) {
  for (unsigned i = 1; i < n; ++i) {
    const auto x = v[i];
    unsigned j = i;
    while (j > 0 && v[j - 1] > x) {
      v[j] = v[j - 1];
      --j;
    }
    v[j] = x;
  }
  while (n > 1) {
    const std::uint32_t x = v[1] + 1;
    for (unsigned i = 2; i < n; ++i) v[i - 2] = v[i];
    n -= 2;
    unsigned i = n;
    while (i > 0 && v[i - 1] > x) {
      v[i] = v[i - 1];
      --i;
    }
    v[i] = x;
    ++n;
  }
  return v[0];
}

struct Slot {
  std::uint64_t *rows, *flip, *care, *tvec;
  std::uint16_t *fan, *fo, *ord, *ord2, *pos, *fo2, *stk;
  std::uint8_t *m, *alive, *alive2, *nxt, *vis;
  std::uint32_t *arr, *arr2, *dist;
};

__device__ Slot carve(std::uint8_t* b, const Layout& l) {
  Slot s;
  s.rows = reinterpret_cast<std::uint64_t*>(b + l.rows);
  s.flip = reinterpret_cast<std::uint64_t*>(b + l.flip);
  s.care = reinterpret_cast<std::uint64_t*>(b + l.care);
  s.tvec = reinterpret_cast<std::uint64_t*>(b + l.tvec);
  s.fan = reinterpret_cast<std::uint16_t*>(b + l.fan);
  s.m = b + l.m;
  s.alive = b + l.alive;
  s.fo = reinterpret_cast<std::uint16_t*>(b + l.fo);
  s.arr = reinterpret_cast<std::uint32_t*>(b + l.arr);
  s.ord = reinterpret_cast<std::uint16_t*>(b + l.ord);
  s.ord2 = reinterpret_cast<std::uint16_t*>(b + l.ord2);
  s.pos = reinterpret_cast<std::uint16_t*>(b + l.pos);
  s.fo2 = reinterpret_cast<std::uint16_t*>(b + l.fo2);
  s.alive2 = b + l.alive2;
  s.arr2 = reinterpret_cast<std::uint32_t*>(b + l.arr2);
  s.dist = reinterpret_cast<std::uint32_t*>(b + l.dist);
  s.stk = reinterpret_cast<std::uint16_t*>(b + l.stk);
  s.nxt = b + l.nxt;
  s.vis = b + l.vis;
  return s;
}

// A tile of T lanes owns one instance. All its lanes run the same scalar control flow on the
// same random numbers; only lane 0 writes the shared state, followed by a tile barrier. Lanes
// split the truth-table words and the candidate scan.
template <unsigned T, bool P>
__device__ void run_instance(const Dev& d, const Slot& sl, unsigned inst, unsigned lane,
                             unsigned tmask, unsigned tbase, int* ctl) {
  std::uint64_t pacc[8] = {0, 0, 0, 0, 0, 0, 0, 0}, pst[4] = {0, 0, 0, 0};
  std::uint64_t plast = 0;
  if constexpr (P) plast = clock64();
  const auto mark = [&](unsigned i) {
    if constexpr (P) {
      const std::uint64_t t = clock64();
      pacc[i] += t - plast;
      plast = t;
    }
  };
  const unsigned w = inst / d.chains;
  const unsigned kr = d.dk[w];
  const unsigned k = kr < kMinK ? kMinK : kr;
  const unsigned sbase = d.soff[w];
  const unsigned S = d.soff[w + 1] - sbase;
  const unsigned W = 1u << (k - kMinK);
  const unsigned F = d.fanins;
  const std::uint8_t* dout = d.dout + sbase;
  const std::uint32_t* req = d.dreq + sbase;
  const std::uint32_t* leaflev = d.dlev + d.loff[w];
  std::uint64_t* rows = sl.rows;

  for (unsigned i = lane; i < S * F; i += T) sl.fan[i] = d.dfan[std::size_t{sbase} * F + i];
  for (unsigned i = lane; i < S; i += T) {
    sl.m[i] = d.dm[sbase + i];
    sl.alive[i] = 1;
  }
  __syncwarp(tmask);
  if (lane == 0) {
    int cost = 0;
    for (unsigned s = 0; s < S; ++s) sl.fo[s] = dout[s];
    for (unsigned s = 0; s < S; ++s) {
      std::uint32_t v[kRewireMaxFanins];
      const unsigned mm = sl.m[s];
      for (unsigned e = 0; e < mm; ++e) {
        const unsigned u = sl.fan[s * F + e] >> 1;
        if (u >= k) {
          ++sl.fo[u - k];
          v[e] = sl.arr[u - k];
        } else {
          v[e] = leaflev[u];
        }
      }
      sl.arr[s] = merge_arrival(v, mm);
      sl.ord[s] = static_cast<std::uint16_t>(s);
      sl.pos[s] = static_cast<std::uint16_t>(s);
      cost += static_cast<int>(mm) - 1;
    }
    ctl[0] = cost;
    ctl[3] = 0;
  }
  __syncwarp(tmask);
  // Truth tables: each lane owns whole word columns, so no lane reads another's words
  // except in the candidate scan, which follows a __syncwarp.
  for (unsigned j = lane; j < W; j += T) {
    for (unsigned i = 0; i < k; ++i) rows[std::size_t{i} * W + j] = var_word(i, j);
    for (unsigned s = 0; s < S; ++s) {
      std::uint64_t acc = ~0ull;
      for (unsigned e = 0; e < sl.m[s]; ++e) {
        const unsigned r = sl.fan[s * F + e];
        std::uint64_t v = rows[std::size_t{r >> 1} * W + j];
        acc &= (r & 1u) ? ~v : v;
      }
      rows[std::size_t{k + s} * W + j] = acc;
    }
  }
  __syncwarp(tmask);

  mark(0);
  Rng rng{(std::uint64_t{d.seed} * 0x9E3779B97F4A7C15ull) ^ (std::uint64_t{inst + 1} * 0xBF58476D1CE4E5B9ull) | 1ull};
  for (int i = 0; i < 4; ++i) rng.next();
  unsigned na = S;

  // A chain stops after P * S rejected moves in a row: a small window runs out of moves
  // that change it long before M, and accepted plateau moves keep a large one going.
  const std::uint64_t want = std::uint64_t{d.patience} * S;
  const unsigned stall_limit = want < d.moves ? static_cast<unsigned>(want) : d.moves;
  unsigned stalled = 0, moves = 0;
  for (; moves < d.moves && (stall_limit == 0 || stalled < stall_limit); ++moves) {
    // 1. A live node.
    unsigned n = rng.below(S);
    for (unsigned t = 0; t < 8 && !sl.alive[n]; ++t) n = rng.below(S);
    if (!sl.alive[n]) {
      for (unsigned s = 0; s < S; ++s)
        if (sl.alive[s]) { n = s; break; }
    }
    const unsigned mn = sl.m[n];
    // 2. Its transitive fanout inside the window.
    std::uint32_t tm[(kMaxSn + 31) / 32];
    for (unsigned i = 0; i < (S + 31) / 32; ++i) tm[i] = 0;
    tm[n >> 5] |= 1u << (n & 31);
    const unsigned pn = sl.pos[n];
    for (unsigned p = pn + 1; p < na; ++p) {
      const unsigned s = sl.ord[p];
      const unsigned ms = sl.m[s];
      for (unsigned e = 0; e < ms; ++e) {
        const unsigned u = sl.fan[s * F + e] >> 1;
        if (u >= k && ((tm[(u - k) >> 5] >> ((u - k) & 31)) & 1u)) {
          tm[s >> 5] |= 1u << (s & 31);
          break;
        }
      }
    }
    mark(1);
    // 3. Care set: flip n, re-simulate its fanout, collect the window outputs that change.
    for (unsigned j = lane; j < W; j += T) {
      // A window output is observed on every minterm, regardless of its fanout.
      std::uint64_t care = dout[n] ? ~0ull : 0ull;
      for (unsigned p = pn; p < na && care != ~0ull; ++p) {
        const unsigned s = sl.ord[p];
        if (!((tm[s >> 5] >> (s & 31)) & 1u)) continue;
        std::uint64_t f;
        if (s == n) {
          f = ~rows[std::size_t{k + s} * W + j];
        } else {
          f = ~0ull;
          const unsigned ms = sl.m[s];
          for (unsigned e = 0; e < ms; ++e) {
            const unsigned r = sl.fan[s * F + e];
            const unsigned u = r >> 1;
            const std::uint64_t v = (u >= k && ((tm[(u - k) >> 5] >> ((u - k) & 31)) & 1u))
                                        ? sl.flip[std::size_t{u - k} * W + j]
                                        : rows[std::size_t{u} * W + j];
            f &= (r & 1u) ? ~v : v;
          }
        }
        sl.flip[std::size_t{s} * W + j] = f;
        if (dout[s]) care |= f ^ rows[std::size_t{k + s} * W + j];
      }
      sl.care[j] = care;
      sl.tvec[j] = rows[std::size_t{k + n} * W + j] & care;
    }
    __syncwarp(tmask);
    mark(2);
    // 4. Candidate fanins: n & c equals n on the care set when onset(n) & care is inside c.
    unsigned adds = d.adds;
    if (mn + adds > F) adds = F > mn ? F - mn : 0;
    std::uint16_t res[kRewireMaxAdds];
    unsigned nres = 0;
    if (adds > 0) {
      const unsigned total = k + S;
      if (d.locality) {
        for (unsigned u = lane; u < total; u += T) sl.dist[u] = 0xffffu;
        __syncwarp(tmask);
        if (lane == 0) sl.dist[k + n] = 0;
        __syncwarp(tmask);
        // One hop per pass. A walk cannot be longer than the window, and a pass that
        // moves no distance is finished. A huge -L therefore costs one window, not L.
        unsigned hops = total - 1;
        if (d.locality < hops) hops = d.locality;
        for (unsigned it = 0; it < hops; ++it) {
          bool changed = false;
          for (unsigned s = lane; s < S; s += T) {
            if (!sl.alive[s]) continue;
            for (unsigned e = 0; e < sl.m[s]; ++e) {
              const unsigned u = sl.fan[s * F + e] >> 1;
              const std::uint32_t ds = sl.dist[k + s], du = sl.dist[u];
              if (ds + 1 < du) {
                atomicMin(&sl.dist[u], ds + 1);
                changed = true;
              }
              if (du + 1 < ds) {
                atomicMin(&sl.dist[k + s], du + 1);
                changed = true;
              }
            }
          }
          __syncwarp(tmask);
          if (!__any_sync(tmask, changed)) break;
        }
      }
      // One lane owns one node and tests both polarities against the same row.
      // Reservoir order stays u+, u-, next u. A 32-lane tile cannot pack 64 literals
      // into one ballot, so the two phases use two masks and are drained together.
      unsigned seen = 0;
      constexpr unsigned tile_bits = T == 32 ? ~0u : (1u << T) - 1u;
      for (unsigned ubase = 0; ubase < total; ubase += T) {
        const unsigned u = ubase + lane;
        bool eligible = false, pos = false, neg = false;
        if (u < total) {
          if (u < kr) eligible = true;
          else if (u < k) eligible = false;  // padding variables
          else {
            const unsigned s = u - k;
            eligible = sl.alive[s] && s != n && !((tm[s >> 5] >> (s & 31)) & 1u);
          }
          if (eligible && d.locality && sl.dist[u] > d.locality) eligible = false;
          for (unsigned e = 0; eligible && e < mn; ++e)
            if ((sl.fan[n * F + e] >> 1) == u) eligible = false;
          if (eligible) {
            pos = true;
            neg = true;
            const std::uint64_t* row = rows + std::size_t{u} * W;
            for (unsigned j = 0; j < W && (pos || neg); ++j) {
              const std::uint64_t word = row[j];
              const std::uint64_t tv = sl.tvec[j];
              if (tv & ~word) pos = false;
              if (tv & word) neg = false;
            }
          }
        }
        unsigned pm = (__ballot_sync(tmask, pos) >> tbase) & tile_bits;
        unsigned nm = (__ballot_sync(tmask, neg) >> tbase) & tile_bits;
        if constexpr (P) {
          const unsigned tb = (__ballot_sync(tmask, eligible) >> tbase) & tile_bits;
          pst[0] += 1;
          pst[1] += __popc(tb);
          pst[2] += __popc(pm) + __popc(nm);
        }
        while (pm | nm) {
          const unsigned b = __ffs(pm | nm) - 1u;
          const unsigned bit = 1u << b;
          const unsigned lit = (ubase + b) << 1;
          if (pm & bit) {
            pm &= ~bit;
            ++seen;
            if (nres < adds) res[nres++] = static_cast<std::uint16_t>(lit);
            else {
              const unsigned r = rng.below(seen);
              if (r < adds) res[r] = static_cast<std::uint16_t>(lit);
            }
          }
          if (nm & bit) {
            nm &= ~bit;
            const unsigned nlit = lit | 1u;
            ++seen;
            if (nres < adds) res[nres++] = static_cast<std::uint16_t>(nlit);
            else {
              const unsigned r = rng.below(seen);
              if (r < adds) res[r] = static_cast<std::uint16_t>(nlit);
            }
          }
        }
      }
    }
    mark(3);
    // 5. Add the picked fanins, then remove every fanin the care set does not need.
    std::uint16_t cur[kMaxList];
    unsigned len = 0;
    for (unsigned e = 0; e < mn; ++e) cur[len++] = sl.fan[n * F + e];
    for (unsigned a = 0; a < nres; ++a) cur[len++] = res[a];
    std::uint8_t perm[kMaxList];
    for (unsigned i = 0; i < len; ++i) perm[i] = static_cast<std::uint8_t>(i);
    for (unsigned i = len; i > 1; --i) {
      const unsigned j = rng.below(i);
      const auto t = perm[i - 1]; perm[i - 1] = perm[j]; perm[j] = t;
    }
    unsigned keep = (1u << len) - 1;
    for (unsigned pi = 0; pi < len && (keep & (keep - 1)); ++pi) {
      const unsigned trial = keep & ~(1u << perm[pi]);
      bool bad = false;
      for (unsigned j = lane; j < W && !bad; j += T) {
        std::uint64_t acc = ~0ull;
        for (unsigned bits = trial; bits; bits &= bits - 1) {
          const unsigned r = cur[__ffs(bits) - 1];
          const std::uint64_t v = rows[std::size_t{r >> 1} * W + j];
          acc &= (r & 1u) ? ~v : v;
        }
        if ((acc ^ rows[std::size_t{k + n} * W + j]) & sl.care[j]) bad = true;
      }
      if (!__any_sync(tmask, bad)) keep = trial;
    }
    mark(4);
    // 6. Lane 0: level check, area change, commit. The original literals are unique
    // and the scan excludes their nodes. Thus the low mn bits are exactly the old
    // fanins, and walking set bits in increasing order preserves the list order.
    if (lane == 0) {
      const unsigned original = (1u << mn) - 1;
      std::uint16_t nl[kMaxList];
      unsigned nlen = 0;
      int accept = 0, delta = 0;
      bool resort = false;
      if (keep != original) {
        for (unsigned bits = keep; bits; bits &= bits - 1) nl[nlen++] = cur[__ffs(bits) - 1];
        for (unsigned s = 0; s < S; ++s) sl.arr2[s] = sl.arr[s];
        bool ok = true;
        {
          std::uint32_t v[kMaxList];
          for (unsigned e = 0; e < nlen; ++e) {
            const unsigned u = nl[e] >> 1;
            v[e] = u >= k ? sl.arr2[u - k] : leaflev[u];
          }
          sl.arr2[n] = merge_arrival(v, nlen);
          ok = sl.arr2[n] <= req[n];
        }
        for (unsigned p = pn + 1; ok && p < na; ++p) {
          const unsigned s = sl.ord[p];
          if (!((tm[s >> 5] >> (s & 31)) & 1u)) continue;
          std::uint32_t v[kRewireMaxFanins];
          for (unsigned e = 0; e < sl.m[s]; ++e) {
            const unsigned u = sl.fan[s * F + e] >> 1;
            v[e] = u >= k ? sl.arr2[u - k] : leaflev[u];
          }
          sl.arr2[s] = merge_arrival(v, sl.m[s]);
          ok = sl.arr2[s] <= req[s];
        }
        if (ok) {
          for (unsigned s = 0; s < S; ++s) { sl.fo2[s] = sl.fo[s]; sl.alive2[s] = sl.alive[s]; }
          for (unsigned bits = keep & ~original; bits; bits &= bits - 1) {
            const unsigned u = cur[__ffs(bits) - 1] >> 1;
            if (u >= k) {
              ++sl.fo2[u - k];
              if (sl.pos[u - k] > pn) resort = true;
            }
          }
          int freed = 0;
          unsigned sp = 0;
          for (unsigned bits = original & ~keep; bits; bits &= bits - 1) {
            const unsigned u = cur[__ffs(bits) - 1] >> 1;
            if (u < k) continue;
            sl.stk[sp++] = static_cast<std::uint16_t>(u - k);
            while (sp) {
              const unsigned s = sl.stk[--sp];
              if (--sl.fo2[s] == 0 && !dout[s] && sl.alive2[s]) {
                sl.alive2[s] = 0;
                resort = true;
                freed += static_cast<int>(sl.m[s]) - 1;
                for (unsigned e = 0; e < sl.m[s]; ++e) {
                  const unsigned c = sl.fan[s * F + e] >> 1;
                  if (c >= k) sl.stk[sp++] = static_cast<std::uint16_t>(c - k);
                }
              }
            }
          }
          delta = (static_cast<int>(nlen) - static_cast<int>(mn)) - freed;
          accept = delta <= 0;
        }
      }
      if (accept) {
        for (unsigned e = 0; e < nlen; ++e) sl.fan[n * F + e] = nl[e];
        sl.m[n] = static_cast<std::uint8_t>(nlen);
        for (unsigned s = 0; s < S; ++s) {
          sl.fo[s] = sl.fo2[s];
          sl.alive[s] = sl.alive2[s];
          sl.arr[s] = sl.arr2[s];
        }
        if (resort) {
          for (unsigned s = 0; s < S; ++s) sl.vis[s] = 0;
          unsigned cnt = 0;
          for (unsigned p = 0; p < na; ++p) {
            const unsigned root = sl.ord[p];
            if (!sl.alive[root] || sl.vis[root]) continue;
            unsigned sp = 0;
            sl.vis[root] = 1;
            sl.nxt[root] = 0;
            sl.stk[sp++] = static_cast<std::uint16_t>(root);
            while (sp) {
              const unsigned t = sl.stk[sp - 1];
              if (sl.nxt[t] < sl.m[t]) {
                const unsigned u = sl.fan[t * F + sl.nxt[t]++] >> 1;
                if (u >= k && !sl.vis[u - k]) {
                  sl.vis[u - k] = 1;
                  sl.nxt[u - k] = 0;
                  sl.stk[sp++] = static_cast<std::uint16_t>(u - k);
                }
              } else {
                sl.ord2[cnt++] = static_cast<std::uint16_t>(t);
                --sp;
              }
            }
          }
          for (unsigned p = 0; p < cnt; ++p) {
            sl.ord[p] = sl.ord2[p];
            sl.pos[sl.ord2[p]] = static_cast<std::uint16_t>(p);
          }
          na = cnt;
        }
        ctl[0] += delta;
        ctl[3] += 1;
      }
      ctl[1] = accept;
      ctl[2] = static_cast<int>(na);
    }
    __syncwarp(tmask);
    na = static_cast<unsigned>(ctl[2]);
    stalled = ctl[1] ? 0 : stalled + 1;
    mark(5);
    // 7. An accepted move changed n's table and, on don't-care minterms, its fanout's.
    if (ctl[1]) {
      const unsigned p0 = sl.pos[n];
      for (unsigned j = lane; j < W; j += T) {
        for (unsigned p = p0; p < na; ++p) {
          const unsigned s = sl.ord[p];
          if (!((tm[s >> 5] >> (s & 31)) & 1u)) continue;
          std::uint64_t acc = ~0ull;
          const unsigned ms = sl.m[s];
          for (unsigned e = 0; e < ms; ++e) {
            const unsigned r = sl.fan[s * F + e];
            const std::uint64_t v = rows[std::size_t{r >> 1} * W + j];
            acc &= (r & 1u) ? ~v : v;
          }
          rows[std::size_t{k + s} * W + j] = acc;
        }
      }
      __syncwarp(tmask);
    }
    mark(6);
  }

  // Results.
  const std::size_t base = std::size_t{sbase} * d.chains + std::size_t{inst % d.chains} * S;
  for (unsigned i = lane; i < S * F; i += T) d.rfan[base * F + i] = sl.fan[i];
  for (unsigned s = 0; s < S; ++s) {
    bool nz = false, nf = false;
    if (sl.alive[s]) {
      for (unsigned j = lane; j < W; j += T) {
        const std::uint64_t v = rows[std::size_t{k + s} * W + j];
        nz |= v != 0;
        nf |= v != ~0ull;
      }
    }
    const bool any_nz = __any_sync(tmask, nz), any_nf = __any_sync(tmask, nf);
    if (lane == 0) {
      d.rm[base + s] = sl.m[s];
      d.rconst[base + s] = !sl.alive[s] ? 0 : (!any_nz ? 1 : (!any_nf ? 2 : 0));
    }
  }
  mark(7);
  if constexpr (P) {
    if (lane == 0) {
      for (unsigned i = 0; i < 8; ++i) atomicAdd(d.prof + i, static_cast<unsigned long long>(pacc[i]));
      for (unsigned i = 0; i < 3; ++i) atomicAdd(d.prof + 8 + i, static_cast<unsigned long long>(pst[i]));
      atomicAdd(d.prof + 11, static_cast<unsigned long long>(moves));
    }
  }
  if (lane == 0) {
    d.racc[inst] = static_cast<std::uint32_t>(ctl[3]);
    d.rcost[inst] = ctl[0];
  }
}

template <unsigned T, bool P>
__global__ __launch_bounds__(kLanes* kWarpsPerBlock) void rewire_kernel(Dev d) {
  constexpr unsigned kTpb = kLanes * kWarpsPerBlock / T;
  const unsigned lane = threadIdx.x & (T - 1);
  const unsigned tib = threadIdx.x / T;
  // Slot i is tile i / blocks of block i % blocks: neighbouring slots, which run neighbouring
  // and often similar windows, spread over the blocks and so over the SMs.
  const unsigned slot = tib * gridDim.x + blockIdx.x;
  if (slot >= d.slots) return;
  const unsigned tbase = (threadIdx.x & 31u) & ~(T - 1u);
  const unsigned tmask = (0xffffffffu >> (32 - T)) << tbase;
  __shared__ int ctl[kTpb][4];
  std::uint8_t* const base = d.scratch + d.slot_off[slot];
  for (unsigned i = slot; i < d.instances; i += d.slots) {
    const unsigned inst = d.perm ? d.perm[i] : i;
    const unsigned w = inst / d.chains;
    const Slot sl = carve(base, make_layout(d.dk[w], d.soff[w + 1] - d.soff[w], d.fanins));
    run_instance<T, P>(d, sl, inst, lane, tmask, tbase, ctl[tib]);
    __syncwarp(tmask);
  }
}

// ------------------------------------------------------------------------------------
// Host: launch and rebuild
// ------------------------------------------------------------------------------------

template <class T>
struct DevArray {
  T* ptr = nullptr;
  ~DevArray() { cudaFree(ptr); }
  DevArray() = default;
  DevArray(const DevArray&) = delete;
  DevArray& operator=(const DevArray&) = delete;
  cudaError_t alloc(std::size_t n) { return cudaMalloc(&ptr, std::max<std::size_t>(n, 1) * sizeof(T)); }
  cudaError_t upload(const std::vector<T>& v) {
    if (auto e = alloc(v.size()); e != cudaSuccess) return e;
    return v.empty() ? cudaSuccess : cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
  }
  cudaError_t download(std::vector<T>& v, std::size_t n) {
    v.resize(n);
    return n ? cudaMemcpy(v.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost) : cudaSuccess;
  }
};

#define REWIRE_CUDA(call)                                                                   \
  do {                                                                                      \
    if (const cudaError_t e_ = (call); e_ != cudaSuccess)                                   \
      return std::unexpected(Error{ErrorCode::kLimit, std::string("rewire: ") + cudaGetErrorString(e_)}); \
  } while (0)

struct RoundResult {
  std::vector<Replacement> replacements;
  std::uint32_t windows = 0, applied = 0;
  std::uint64_t window_ands = 0, accepted = 0, kernel_ns = 0;
};

// The replacement of one window: each output becomes an AND tree over its supernode's
// fanins, merged by arrival level. Empty when the window gains nothing.
std::optional<Replacement> rebuild_window(const Window& win, unsigned F, const std::uint8_t* m,
                                          const std::uint8_t* cst, const std::uint16_t* fan) {
  const unsigned S = static_cast<unsigned>(win.roots.size());
  const unsigned k = std::max<unsigned>(kMinK, static_cast<unsigned>(win.leaves.size()));
  Replacement rep;
  std::vector<RepRef> ref(S);
  std::vector<std::uint32_t> arr(S, 0);
  std::vector<char> done(S, 0);
  std::vector<std::pair<std::uint32_t, RepRef>> items;
  const auto by_level = [](const auto& l, const auto& r) { return l.first < r.first; };
  const auto build = [&](auto&& self, unsigned s) -> void {
    if (done[s]) return;
    done[s] = 1;
    if (cst[s]) {
      ref[s] = RepRef::old_lit(cst[s] == 1 ? kLitFalse : kLitTrue);
      return;
    }
    for (unsigned e = 0; e < m[s]; ++e) {
      const unsigned u = fan[s * F + e] >> 1;
      if (u >= k) self(self, u - k);
    }
    items.clear();
    for (unsigned e = 0; e < m[s]; ++e) {
      const unsigned r = fan[s * F + e];
      const unsigned u = r >> 1;
      const RepRef x = u < k ? RepRef::old_lit(make_lit(win.leaves[u], false)) : ref[u - k];
      items.emplace_back(u < k ? win.leaflev[u] : arr[u - k], (r & 1u) ? !x : x);
    }
    std::stable_sort(items.begin(), items.end(), by_level);
    while (items.size() > 1) {
      const auto a = items[0], b = items[1];
      items.erase(items.begin(), items.begin() + 2);
      rep.ands.push_back({a.second, b.second});
      const std::pair<std::uint32_t, RepRef> merged{
          std::max(a.first, b.first) + 1,
          RepRef::local(static_cast<std::uint32_t>(rep.ands.size() - 1))};
      items.insert(std::upper_bound(items.begin(), items.end(), merged, by_level), merged);
    }
    ref[s] = items[0].second;
    arr[s] = items[0].first;
  };
  for (unsigned s = 0; s < S; ++s) {
    if (!win.out[s]) continue;
    build(build, s);
    rep.roots.push_back(win.roots[s]);
    rep.outputs.push_back(ref[s]);
  }
  if (rep.ands.size() > win.ands) return std::nullopt;
  return rep;
}

Result<RoundResult> run_windows(const std::vector<Window>& windows, const RewireOptions& o,
                                std::uint32_t seed, Pool& pool) {
  RoundResult out;
  out.windows = static_cast<std::uint32_t>(windows.size());
  if (windows.empty()) return out;
  const unsigned F = o.fanins, C = o.chains;
  const std::size_t nw = windows.size(), inst = nw * C;
  // Packed by window: offsets first, then every window copies its rows in parallel.
  std::vector<std::uint32_t> soff(nw + 1, 0), loff(nw + 1, 0);
  unsigned kmax = kMinK, smax = 1;
  for (std::size_t w = 0; w < nw; ++w) {
    const auto& win = windows[w];
    const auto S = static_cast<unsigned>(win.roots.size());
    soff[w + 1] = soff[w] + S;
    loff[w + 1] = loff[w] + static_cast<std::uint32_t>(win.leaves.size());
    kmax = std::max<unsigned>(kmax, static_cast<unsigned>(win.leaves.size()));
    smax = std::max(smax, S);
    out.window_ands += win.ands;
  }
  const std::size_t sn = soff[nw];
  std::vector<std::uint8_t> hk(nw), hm(sn), hout(sn);
  std::vector<std::uint16_t> hfan(sn * F);
  std::vector<std::uint32_t> hreq(sn), hlev(loff[nw]);
  pool.run(nw, 1024, [&](std::size_t w, unsigned) {
    const auto& win = windows[w];
    hk[w] = static_cast<std::uint8_t>(win.leaves.size());
    std::copy(win.m.begin(), win.m.end(), hm.begin() + soff[w]);
    std::copy(win.out.begin(), win.out.end(), hout.begin() + soff[w]);
    std::copy(win.req.begin(), win.req.end(), hreq.begin() + soff[w]);
    std::copy(win.fan.begin(), win.fan.end(), hfan.begin() + std::size_t{soff[w]} * F);
    std::copy(win.leaflev.begin(), win.leaflev.end(), hlev.begin() + loff[w]);
  });
  // The device indexes leaves up to the padded k, so the leaf list of a small window is
  // padded by the device only; window leaves stay below kRewireMaxLeaves.
  Dev d{};
  d.instances = static_cast<unsigned>(inst);
  d.chains = C;
  d.fanins = F;
  d.adds = o.adds;
  d.locality = o.locality;
  d.moves = o.moves;
  d.patience = o.patience;
  d.seed = seed;
  int device = 0, sms = 0;
  REWIRE_CUDA(cudaGetDevice(&device));
  REWIRE_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  std::size_t free_bytes = 0, total_bytes = 0;
  REWIRE_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
  const std::size_t budget = std::min<std::size_t>(free_bytes / 3, std::size_t{3} << 30);
  const unsigned words = 1u << (kmax - kMinK);
  unsigned tile = rewire_tile(words, inst);
  int per_sm = 1;
  cudaError_t occ = cudaSuccess;
  switch (tile) {
    case 4: occ = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, rewire_kernel<4, false>, kThreads, 0); break;
    case 8: occ = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, rewire_kernel<8, false>, kThreads, 0); break;
    case 16: occ = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, rewire_kernel<16, false>, kThreads, 0); break;
    default: tile = 32; occ = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, rewire_kernel<32, false>, kThreads, 0); break;
  }
  REWIRE_CUDA(occ);
  const unsigned ipb = kThreads / tile;
  // The slot count is that of a scratch sized for the largest leaf count and the largest
  // supernode count of the round: more concurrent tiles were measured slower on wide windows.
  std::size_t slots = std::min(inst, static_cast<std::size_t>(sms) * static_cast<unsigned>(std::max(per_sm, 1)) * ipb);
  slots = std::min<std::size_t>(slots, std::max<std::size_t>(budget / make_layout(kmax, smax, F).stride, ipb));
  slots = (slots + ipb - 1) / ipb * ipb;
  d.slots = static_cast<unsigned>(slots);
  const bool sort_wide = tile <= 4 && inst >= 32768;
  std::vector<std::uint32_t> hp;
  if (sort_wide) {
    std::vector<std::uint32_t> ord(nw);
    std::iota(ord.begin(), ord.end(), 0u);
    std::stable_sort(ord.begin(), ord.end(), [&](std::uint32_t a, std::uint32_t b) {
      return soff[a + 1] - soff[a] > soff[b + 1] - soff[b];
    });
    hp.reserve(inst);
    for (auto w : ord) for (unsigned c = 0; c < C; ++c) hp.push_back(w * C + c);
  }
  // Each slot holds the largest scratch among the instances it runs, each sized for its own
  // window's leaves and supernodes: far below the round's largest of both on most slots.
  std::vector<std::uint64_t> hoff(slots + 1, 0);
  for (std::size_t i = 0; i < inst; ++i) {
    const std::size_t w = (sort_wide ? hp[i] : i) / C;
    auto& h = hoff[i % slots + 1];
    h = std::max<std::uint64_t>(h, make_layout(hk[w], soff[w + 1] - soff[w], F).stride);
  }
  for (std::size_t i = 0; i < slots; ++i) hoff[i + 1] += hoff[i];

  DevArray<std::uint8_t> dk, dm, dout, rm, rconst, scratch;
  DevArray<std::uint16_t> dfan, rfan;
  DevArray<std::uint32_t> dsoff, dloff, dreq, dlev, racc;
  DevArray<std::int32_t> rcost;
  DevArray<std::uint32_t> perm;
  DevArray<std::uint64_t> slot_off;
  if (sort_wide) {
    REWIRE_CUDA(perm.upload(hp));
    d.perm = perm.ptr;
  }
  REWIRE_CUDA(slot_off.upload(hoff));
  d.slot_off = slot_off.ptr;
  REWIRE_CUDA(dk.upload(hk));
  REWIRE_CUDA(dsoff.upload(soff));
  REWIRE_CUDA(dloff.upload(loff));
  REWIRE_CUDA(dm.upload(hm));
  REWIRE_CUDA(dfan.upload(hfan));
  REWIRE_CUDA(dout.upload(hout));
  REWIRE_CUDA(dreq.upload(hreq));
  REWIRE_CUDA(dlev.upload(hlev));
  const std::size_t rn = sn * C;
  REWIRE_CUDA(rm.alloc(rn));
  REWIRE_CUDA(rconst.alloc(rn));
  REWIRE_CUDA(rfan.alloc(rn * F));
  REWIRE_CUDA(racc.alloc(inst));
  REWIRE_CUDA(rcost.alloc(inst));
  REWIRE_CUDA(scratch.alloc(hoff[slots]));
  d.dk = dk.ptr; d.soff = dsoff.ptr; d.loff = dloff.ptr; d.dm = dm.ptr; d.dfan = dfan.ptr;
  d.dout = dout.ptr; d.dreq = dreq.ptr; d.dlev = dlev.ptr;
  d.rm = rm.ptr; d.rfan = rfan.ptr; d.rconst = rconst.ptr;
  d.racc = racc.ptr; d.rcost = rcost.ptr; d.scratch = scratch.ptr;

  const auto t0 = Clock::now();
  const unsigned blocks = d.slots / ipb;
#define RW_LAUNCH(T) rewire_kernel<T, false><<<blocks, kThreads>>>(d)
  switch (tile) {
    case 4: RW_LAUNCH(4); break;
    case 8: RW_LAUNCH(8); break;
    case 16: RW_LAUNCH(16); break;
    default: RW_LAUNCH(32); break;
  }
#undef RW_LAUNCH
  REWIRE_CUDA(cudaGetLastError());
  REWIRE_CUDA(cudaDeviceSynchronize());
  out.kernel_ns = ns_since(t0);

  std::vector<std::uint8_t> frm, fconst;
  std::vector<std::uint16_t> ffan;
  std::vector<std::uint32_t> facc;
  std::vector<std::int32_t> fcost;
  REWIRE_CUDA(rm.download(frm, rn));
  REWIRE_CUDA(rconst.download(fconst, rn));
  REWIRE_CUDA(rfan.download(ffan, rn * F));
  REWIRE_CUDA(racc.download(facc, inst));
  REWIRE_CUDA(rcost.download(fcost, inst));

  // Windows rebuild in parallel; the replacements keep the window order.
  std::vector<std::optional<Replacement>> reps(nw);
  pool.run(nw, 256, [&](std::size_t w, unsigned) {
    // The chain with the lowest cost; the first one wins ties.
    unsigned best = 0;
    for (unsigned c = 1; c < C; ++c)
      if (fcost[w * C + c] < fcost[w * C + best]) best = c;
    if (facc[w * C + best] == 0) return;
    const std::size_t base = std::size_t{soff[w]} * C + std::size_t{best} * (soff[w + 1] - soff[w]);
    reps[w] = rebuild_window(windows[w], F, frm.data() + base, fconst.data() + base,
                             ffan.data() + base * F);
  });
  for (std::size_t w = 0; w < nw; ++w) {
    unsigned best = 0;
    for (unsigned c = 1; c < C; ++c)
      if (fcost[w * C + c] < fcost[w * C + best]) best = c;
    out.accepted += facc[w * C + best];
    if (!reps[w]) continue;
    out.replacements.push_back(std::move(*reps[w]));
    ++out.applied;
  }
  return out;
}

}  // namespace

Result<Aig> rewire(const Aig& input, std::uint32_t max_depth, const RewireOptions& options,
                   RewireReport* report) {
  RewireOptions o = options;
  o.leaves = std::clamp(o.leaves, kRewireMinLeaves, kRewireMaxLeaves);
  o.window = std::clamp(o.window, kRewireMinWindow, kRewireMaxWindow);
  o.fanins = std::clamp(o.fanins, kRewireMinFanins, kRewireMaxFanins);
  o.adds = std::min(o.adds, kRewireMaxAdds);
  o.chains = std::clamp(o.chains, 1u, kRewireMaxChains);
  // Distance past the largest window is the same as reaching every node in it.
  if (o.locality > o.window + o.leaves) o.locality = o.window + o.leaves;
  Canonicalizer canon;
  canon.keep_old_to_new(false);
  auto start = canon.run(input);
  if (!start) return std::unexpected(start.error());
  Aig cur = std::move(*start);
  // The windows use plain allocations and size their scratch by the free memory.
  REWIRE_CUDA(detail::trim_pool());
  const auto t_begin = Clock::now();
  Pool pool(detail::available_cpus());
  Selector selector(o, pool);
  for (unsigned round = 0; round < o.rounds && cur.num_ands() > 0; ++round) {
    if (o.seconds > 0 && ns_since(t_begin) > static_cast<std::uint64_t>(o.seconds * 1e9)) break;
    const auto t_round = Clock::now();
    RewireRound stats;
    stats.ands_before = cur.num_ands();
    auto t = Clock::now();
    const GraphInfo info(cur);

    const std::uint32_t seed = o.seed * 7919u + round;
    auto windows = selector.select(info, seed);
    stats.select_ns = ns_since(t);
    auto result = run_windows(windows, o, seed, pool);
    if (!result) return std::unexpected(result.error());
    stats.windows = result->windows;
    stats.window_ands = result->window_ands;
    stats.accepted = result->accepted;
    stats.kernel_ns = result->kernel_ns;
    t = Clock::now();
    if (!result->replacements.empty()) {
      auto next = canon.run(cur, result->replacements);
      if (!next) return std::unexpected(next.error());
      stats.dropped = canon.dropped();
      stats.applied = result->applied;
      // Equal AND counts are kept: the structure moved, which the next windows can use.
      if (next->num_ands() <= cur.num_ands() && depth(*next) <= max_depth) cur = std::move(*next);
    }
    stats.rebuild_ns = ns_since(t);
    stats.ands_after = cur.num_ands();
    stats.total_ns = ns_since(t_round);
    if (report) report->rounds.push_back(stats);
  }
  return cur;
}

}  // namespace aig::gpu
