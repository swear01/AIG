#include "balance/balance.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "analysis/cpu_executor.hpp"

namespace aig {
namespace {

// Each tree adds at most as many ANDs as it owns. The table and graph can
// therefore be sized up front without allocating in the rebuild loop.
class Builder {
 public:
  explicit Builder(const Aig& src)
      : graph(Aig::with_inputs(src.num_pis)),
        levels_(src.first_and(), 0),
        table_(std::bit_ceil(std::max<std::size_t>(16, 2 * std::size_t{src.num_ands()}))) {
    graph.fanin0.reserve(src.num_nodes());
    graph.fanin1.reserve(src.num_nodes());
    graph.pos.reserve(src.num_pos());
    levels_.reserve(src.num_nodes());
  }

  Lit lookup(Lit a, Lit b) const {
    if (a > b) std::swap(a, b);
    if (const auto reduced = simplify(a, b); reduced != kLitInvalid) return reduced;
    const auto id = table_[slot(a, b)];
    return id == 0 ? kLitInvalid : make_lit(id);
  }

  Lit add(Lit a, Lit b) {
    if (a > b) std::swap(a, b);
    if (const auto reduced = simplify(a, b); reduced != kLitInvalid) return reduced;
    auto& id = table_[slot(a, b)];
    if (id != 0) return make_lit(id);
    id = graph.num_nodes();
    levels_.push_back(1 + std::max(level(a), level(b)));
    return graph.add_and(a, b);
  }

  std::uint32_t level(Lit lit) const { return levels_[lit_id(lit)]; }

  Aig finish() {
    std::vector<Lit> live(graph.num_nodes(), kLitInvalid);
    for (Lit output : graph.pos) live[lit_id(output)] = 0;
    for (NodeId id = graph.num_nodes(); id-- > graph.first_and();) {
      if (live[id] == kLitInvalid) continue;
      live[lit_id(graph.fanin0[id])] = 0;
      live[lit_id(graph.fanin1[id])] = 0;
    }
    for (NodeId id = 0; id < graph.first_and(); ++id) live[id] = make_lit(id);
    const auto remap = [&](Lit lit) {
      return lit_not_cond(live[lit_id(lit)], lit_is_complement(lit));
    };
    NodeId next = graph.first_and();
    for (NodeId id = next; id < graph.num_nodes(); ++id) {
      if (live[id] == kLitInvalid) continue;
      graph.fanin0[next] = remap(graph.fanin0[id]);
      graph.fanin1[next] = remap(graph.fanin1[id]);
      live[id] = make_lit(next++);
    }
    graph.fanin0.resize(next);
    graph.fanin1.resize(next);
    for (auto& output : graph.pos) output = remap(output);
    return std::move(graph);
  }

  Aig graph;

 private:
  static Lit simplify(Lit a, Lit b) {
    if (a == kLitFalse || a == lit_not(b)) return kLitFalse;
    if (a == kLitTrue || a == b) return b;
    return kLitInvalid;
  }

  std::size_t slot(Lit a, Lit b) const {
    const std::uint64_t key = (std::uint64_t{a} << 32) | b;
    const auto hash = (key ^ (key >> 33)) * 0xff51afd7ed558ccdULL;
    const auto mask = table_.size() - 1;
    auto i = static_cast<std::size_t>(hash ^ (hash >> 33)) & mask;
    while (const auto id = table_[i]) {
      if (graph.fanin0[id] == a && graph.fanin1[id] == b) break;
      i = (i + 1) & mask;
    }
    return i;
  }

  std::vector<std::uint32_t> levels_;
  std::vector<NodeId> table_;
};

Lit build_tree(std::span<Lit> leaves, Builder& builder, bool prefer_sharing) {
  if (leaves.size() == 2) return builder.add(leaves.front(), leaves.back());
  const auto later = [&](Lit a, Lit b) {
    const auto lhs = builder.level(a), rhs = builder.level(b);
    return lhs == rhs ? a > b : lhs > rhs;
  };
  // A heap avoids quadratic probing and movement on wide conjunctions.
  if (leaves.size() > 64) {
    std::ranges::make_heap(leaves, later);
    while (leaves.size() > 1) {
      std::ranges::pop_heap(leaves, later);
      const auto a = leaves.back();
      leaves = leaves.first(leaves.size() - 1);
      std::ranges::pop_heap(leaves, later);
      leaves.back() = builder.add(a, leaves.back());
      std::ranges::push_heap(leaves, later);
    }
    return leaves.front();
  }

  std::ranges::sort(leaves, later);
  while (leaves.size() > 1) {
    const auto a = leaves.back();
    leaves = leaves.first(leaves.size() - 1);
    auto partner = leaves.end() - 1;
    const auto second_level = builder.level(*partner);
    for (auto it = leaves.end(); it != leaves.begin();) {
      --it;
      if (!prefer_sharing && builder.level(*it) != second_level) break;
      if (builder.lookup(a, *it) != kLitInvalid) {
        std::iter_swap(it, partner);
        break;
      }
    }
    const auto combined = builder.add(a, *partner);
    leaves = leaves.first(leaves.size() - 1);
    if (std::ranges::find(leaves, combined) != leaves.end()) continue;
    // Equal-level nodes stay ahead of the newly merged node.
    auto* it = leaves.data() + leaves.size();
    while (it != leaves.data() && builder.level(it[-1]) < builder.level(combined)) {
      *it = it[-1];
      --it;
    }
    *it = combined;
    leaves = {leaves.data(), leaves.size() + 1};
  }
  return leaves.front();
}

struct Trees {
  explicit Trees(const Aig& graph, CpuExecutor& executor)
      : offsets(std::size_t{graph.num_nodes()} + 1, 0) {
    if (executor.threads() > 1 && graph.num_ands() >= 32'768) {
      prepare_parallel(graph, executor);
      return;
    }
    std::vector<std::uint8_t> uses(graph.num_nodes(), 0);
    const auto use = [&](Lit lit) {
      auto& count = uses[lit_id(lit)];
      count = (lit_is_complement(lit) || count != 0) ? 2 : 1;
    };
    for (NodeId id = graph.first_and(); id < graph.num_nodes(); ++id) {
      use(graph.fanin0[id]);
      use(graph.fanin1[id]);
    }
    for (Lit output : graph.pos) uses[lit_id(output)] = 2;

    // Each inlined AND has one regular use. The trees partition the ANDs,
    // so every extraction can write into its own pre-sized slice.
    std::vector<std::uint32_t> size(graph.num_nodes(), 0);
    const auto inline_and = [&](Lit lit) {
      const auto id = lit_id(lit);
      return id >= graph.first_and() && uses[id] == 1;
    };
    for (NodeId id = graph.first_and(); id < graph.num_nodes(); ++id) {
      const auto a = graph.fanin0[id], b = graph.fanin1[id];
      size[id] = (inline_and(a) ? size[lit_id(a)] : 1) +
                 (inline_and(b) ? size[lit_id(b)] : 1);
      offsets[id + 1] = offsets[id] + (uses[id] == 1 ? 0 : size[id]);
    }
    leaves.resize(offsets.back());
    executor.for_each(graph.first_and(), graph.num_nodes(), 4096, [&](NodeId root) {
      collect(graph, root, at(root), inline_and);
    });
  }

  std::span<Lit> at(NodeId root) {
    return std::span(leaves).subspan(offsets[root], offsets[root + 1] - offsets[root]);
  }

  std::vector<std::uint32_t> offsets;
  std::vector<Lit> leaves;

 private:
  template <typename InlineAnd>
  static void collect(const Aig& graph, NodeId root, std::span<Lit> segment,
                      InlineAnd inline_and) {
    if (segment.empty()) return;
    if (segment.size() == 2) {
      segment[0] = graph.fanin0[root];
      segment[1] = graph.fanin1[root];
      return;
    }
    // The unvisited DFS stack and final leaves share the slice.
    auto stack = segment.end();
    auto out = segment.begin();
    *--stack = make_lit(root);
    while (stack != segment.end()) {
      const Lit lit = *stack++;
      const NodeId id = lit_id(lit);
      if (id == root || inline_and(lit)) {
        *--stack = graph.fanin1[id];
        *--stack = graph.fanin0[id];
      } else {
        *out++ = lit;
      }
    }
  }

  void prepare_parallel(const Aig& graph, CpuExecutor& executor) {
    // A single regular use records the parent. Shared, complemented and PO
    // uses stop expansion. Unused ANDs are also roots.
    constexpr NodeId kBoundary = kLitInvalid;
    const auto first = graph.first_and(), end = graph.num_nodes();
    std::vector<NodeId> parent(end, 0);
    const auto use = [&](Lit lit, NodeId user) {
      const auto id = lit_id(lit);
      if (id < first) return;
      static_assert(std::atomic_ref<NodeId>::required_alignment <= alignof(NodeId));
      const std::atomic_ref<NodeId> mark(parent[id]);
      auto old = mark.load(std::memory_order_relaxed);
      if (old == kBoundary) return;
      if (lit_is_complement(lit) || old != 0 ||
          !mark.compare_exchange_strong(old, user, std::memory_order_relaxed))
        mark.store(kBoundary, std::memory_order_relaxed);
    };
    constexpr std::uint32_t kGrain = 4096;
    executor.for_each(first, end, kGrain, [&](NodeId id) {
      use(graph.fanin0[id], id);
      use(graph.fanin1[id], id);
    });
    for (Lit output : graph.pos) parent[lit_id(output)] = kBoundary;

    const auto inline_and = [&](Lit lit) {
      const auto p = parent[lit_id(lit)];
      return p != 0 && p != kBoundary;
    };
    const auto leaf_count = [&](NodeId root) {
      const auto left = lit_id(graph.fanin0[root]), right = lit_id(graph.fanin1[root]);
      if (parent[left] != root && parent[right] != root) return 2u;
      // Parent links let each root size its tree without a temporary DFS stack.
      std::uint32_t count = 1;
      for (NodeId id = root, previous = root;;) {
        const auto a = lit_id(graph.fanin0[id]), b = lit_id(graph.fanin1[id]);
        if (previous != a && previous != b) {
          ++count;
          if (parent[a] == id) {
            previous = std::exchange(id, a);
            continue;
          }
        }
        if (previous != b && parent[b] == id) {
          previous = std::exchange(id, b);
          continue;
        }
        if (id == root) return count;
        previous = std::exchange(id, parent[id]);
      }
    };

    const auto chunks = 1 + (graph.num_ands() - 1) / kGrain;
    std::vector<std::uint32_t> bases(chunks + 1, 0);
    executor.for_each(0, chunks, 1, [&](std::uint32_t chunk) {
      const auto begin = first + chunk * kGrain;
      const auto limit = std::min(begin + kGrain, end);
      std::uint32_t sum = 0;
      for (auto id = begin; id < limit; ++id) {
        if (!inline_and(make_lit(id))) sum += leaf_count(id);
        offsets[id + 1] = sum;
      }
      bases[chunk + 1] = sum;
    });
    std::partial_sum(bases.begin(), bases.end(), bases.begin());
    leaves.resize(bases.back());
    const auto storage = std::span(leaves);
    executor.for_each(0, chunks, 1, [&](std::uint32_t chunk) {
      const auto begin = first + chunk * kGrain;
      const auto limit = std::min(begin + kGrain, end);
      const auto base = bases[chunk];
      auto start = base;
      for (auto id = begin; id < limit; ++id) {
        auto& next = offsets[id + 1];
        next += base;
        collect(graph, id, storage.subspan(start, next - start), inline_and);
        start = next;
      }
    });
  }
};

Result<Aig> rebuild(const Aig& graph, Trees& trees, std::uint32_t bound, bool prefer_sharing) {
  Builder builder(graph);
  std::vector<Lit> mapped(graph.num_nodes(), kLitInvalid);
  std::vector<Lit> seen(graph.num_nodes(), kLitInvalid);
  for (NodeId id = 0; id < graph.first_and(); ++id) mapped[id] = make_lit(id);

  struct Frame {
    NodeId root;
    std::uint32_t next;
    std::uint32_t count;
  };
  std::vector<Frame> stack;
  stack.reserve(graph.num_ands());
  std::vector<Lit> work;
  std::size_t widest = 0;
  for (NodeId id = graph.first_and(); id < graph.num_nodes(); ++id)
    widest = std::max(widest, trees.at(id).size());
  work.reserve(widest);

  const auto push = [&](NodeId root) {
    // Contradictions collapse before visiting dependencies.
    auto leaves = trees.at(root);
    if (leaves.size() == 2 && lit_id(leaves[0]) != lit_id(leaves[1])) {
      stack.push_back({root, 0, 2});
      return;
    }
    std::uint32_t count = 0;
    for (Lit leaf : leaves) {
      const auto id = lit_id(leaf);
      const Lit mark = make_lit(root, lit_is_complement(leaf));
      if (seen[id] == mark) continue;
      if (seen[id] == lit_not(mark)) {
        mapped[root] = kLitFalse;
        return;
      }
      seen[id] = mark;
      leaves[count++] = leaf;
    }
    stack.push_back({root, 0, count});
  };
  const auto remap = [&](Lit lit) {
    return lit_not_cond(mapped[lit_id(lit)], lit_is_complement(lit));
  };

  for (Lit output : graph.pos) {
    const auto root = lit_id(output);
    if (mapped[root] == kLitInvalid) push(root);
    while (!stack.empty()) {
      auto& frame = stack.back();
      auto leaves = trees.at(frame.root).first(frame.count);
      if (frame.next < frame.count) {
        const auto leaf = lit_id(leaves[frame.next++]);
        if (mapped[leaf] == kLitInvalid) push(leaf);
      } else {
        if (leaves.size() == 2) {
          mapped[frame.root] = builder.add(remap(leaves[0]), remap(leaves[1]));
        } else {
          work.clear();
          for (Lit leaf : leaves) work.push_back(remap(leaf));
          mapped[frame.root] = build_tree(work, builder, prefer_sharing);
        }
        stack.pop_back();
      }
    }
    const Lit balanced = remap(output);
    if (builder.level(balanced) > bound)
      return std::unexpected(Error{ErrorCode::kInvalidGraph, "balance exceeds --max-depth"});
    builder.graph.pos.push_back(balanced);
  }
  return builder.finish();
}

}  // namespace

Result<Aig> balance(const Aig& graph, std::uint32_t max_depth, bool prefer_sharing,
                    CpuExecutor& executor) {
  if (auto valid = check_topological(graph); !valid) return std::unexpected(valid.error());
  Trees trees(graph, executor);
  if (prefer_sharing) {
    // Keep the level-first plan available if wider sharing spends too much slack.
    auto alternate = trees;
    auto result = rebuild(graph, alternate, max_depth, true);
    if (result) return result;
  }
  return rebuild(graph, trees, max_depth, false);
}

}  // namespace aig
