#include "merge.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <utility>

namespace aig::step_check {

namespace {

using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr unsigned kCutLeaves = 4;
// Truth table of each leaf position.
constexpr std::array<u16, kCutLeaves> kLeafTable{0xaaaa, 0xcccc, 0xf0f0, 0xff00};

// A function of at most 4 nodes. Leaves ascend; the table does not depend on unused positions.
struct Cut {
  std::array<NodeId, kCutLeaves> leaf{};
  u16 table = 0;
  std::uint8_t size = 0;

  std::span<const NodeId> leaves() const { return {leaf.data(), size}; }
  bool same_leaves(const Cut& other) const { return std::ranges::equal(leaves(), other.leaves()); }
  // Complemented when needed, so that a function and its complement have one key.
  u16 key() const { return (table & 1) ? static_cast<u16>(~table) : table; }
};

// The table of `cut` over the leaves of `merged`, which include those of `cut`.
u16 expand_table(const Cut& cut, const Cut& merged) {
  std::array<unsigned, kCutLeaves> position{};
  for (unsigned i = 0; i < cut.size; ++i) {
    for (unsigned j = 0; j < merged.size; ++j) {
      if (merged.leaf[j] == cut.leaf[i]) position[i] = j;
    }
  }
  unsigned table = 0;
  for (unsigned row = 0; row < 16; ++row) {
    unsigned cut_row = 0;
    for (unsigned i = 0; i < cut.size; ++i) cut_row |= ((row >> position[i]) & 1u) << i;
    table |= ((cut.table >> cut_row) & 1u) << row;
  }
  return static_cast<u16>(table);
}

// Removes the leaves the table does not depend on.
void drop_unused_leaves(Cut& cut) {
  for (unsigned i = 0; i < cut.size;) {
    const unsigned when_1 = (cut.table & kLeafTable[i]) >> (1u << i);
    const unsigned when_0 = cut.table & static_cast<u16>(~kLeafTable[i]);
    if (when_1 != when_0) {
      ++i;
      continue;
    }
    unsigned table = 0;
    for (unsigned row = 0; row < 16; ++row) {
      const unsigned below = row & ((1u << i) - 1);
      const unsigned above = (row >> i) << (i + 1);
      table |= ((cut.table >> ((below | above) & 15u)) & 1u) << row;
    }
    cut.table = static_cast<u16>(table);
    std::copy(cut.leaf.begin() + i + 1, cut.leaf.begin() + cut.size, cut.leaf.begin() + i);
    cut.leaf[--cut.size] = 0;
  }
}

// Union of two ascending leaf lists; false when it has more than 4 leaves.
bool merge_leaves(const Cut& x, const Cut& y, Cut& out) {
  out.size = 0;
  for (unsigned i = 0, j = 0; i < x.size || j < y.size;) {
    if (out.size == kCutLeaves) return false;
    const bool take_x = j == y.size || (i < x.size && x.leaf[i] <= y.leaf[j]);
    const NodeId next = take_x ? x.leaf[i] : y.leaf[j];
    if (i < x.size && x.leaf[i] == next) ++i;
    if (j < y.size && y.leaf[j] == next) ++j;
    out.leaf[out.size++] = next;
  }
  return true;
}

u64 hash_cut(const Cut& cut) {
  u64 h = cut.key() * 0x9e3779b97f4a7c15ull + cut.size;
  for (NodeId leaf : cut.leaves()) {
    h = (h ^ leaf) * 0xff51afd7ed558ccdull;
    h ^= h >> 31;
  }
  return h;
}

u64 hash_literals(std::span<const Lit> literals) {
  u64 h = 1469598103934665603ull;
  for (Lit literal : literals) {
    h = (h ^ literal) * 0x9e3779b97f4a7c15ull;
    h ^= h >> 29;
  }
  return h;
}

// Power of two above `entries`, so that a linear probe always meets an empty slot.
u64 table_size(u64 entries) {
  u64 size = 1;
  while (size <= entries) size *= 2;
  return size;
}

// Every cut kept so far, by node and by function.
class CutTable {
 public:
  CutTable(u32 num_pis, u64 max_ands, unsigned per_node)
      : num_pis_(num_pis), per_node_(per_node), slots_(table_size(max_ands * per_node), 0) {}

  // A literal equal to a & b, or kLitInvalid after collecting the cuts of a & b for add().
  Lit find(Lit a, Lit b) {
    load(a, cuts_a_);
    load(b, cuts_b_);
    found_.clear();
    for (const Cut& x : cuts_a_) {
      for (const Cut& y : cuts_b_) {
        Cut cut;
        if (!merge_leaves(x, y, cut)) continue;
        cut.table = expand_table(x, cut) & expand_table(y, cut);
        drop_unused_leaves(cut);
        const bool complement = (cut.table & 1) != 0;  // value when every leaf is 0
        if (cut.size == 0) return complement ? kLitTrue : kLitFalse;
        if (cut.size == 1) return make_lit(cut.leaf[0], complement);
        if (std::ranges::none_of(found_, [&](const Cut& c) { return c.same_leaves(cut); })) {
          found_.push_back(cut);
        }
      }
    }
    for (const Cut& cut : found_) {
      for (u64 i = hash_cut(cut) & mask(); slots_[i] != 0; i = (i + 1) & mask()) {
        const Cut& other = cuts_[slots_[i]];
        if (other.key() == cut.key() && other.same_leaves(cut)) {
          return make_lit(owner_[slots_[i]], ((cut.table ^ other.table) & 1) != 0);
        }
      }
    }
    std::ranges::stable_sort(found_, {}, &Cut::size);
    if (found_.size() > per_node_) found_.resize(per_node_);
    return kLitInvalid;
  }

  // Keeps the cuts collected by the last find() for `node`, the next AND.
  void add(NodeId node) {
    for (const Cut& cut : found_) {
      u64 i = hash_cut(cut) & mask();
      while (slots_[i] != 0) i = (i + 1) & mask();
      slots_[i] = static_cast<u32>(cuts_.size());
      cuts_.push_back(cut);
      owner_.push_back(node);
    }
    end_.push_back(static_cast<u32>(cuts_.size()));
  }

 private:
  u64 mask() const { return slots_.size() - 1; }

  // The cuts of a literal: its node alone, then the kept cuts of the node.
  void load(Lit literal, std::vector<Cut>& out) const {
    const NodeId node = lit_id(literal);
    out.assign(1, Cut{{node}, kLeafTable[0], 1});
    if (node > num_pis_) {
      const u32 index = node - num_pis_;
      out.insert(out.end(), cuts_.begin() + end_[index - 1], cuts_.begin() + end_[index]);
    }
    if (lit_is_complement(literal)) {
      for (Cut& cut : out) cut.table = static_cast<u16>(~cut.table);
    }
  }

  u32 num_pis_;
  unsigned per_node_;
  std::vector<Cut> cuts_{Cut{}};  // entry 0 is unused: slot value 0 is empty
  std::vector<NodeId> owner_{0};
  std::vector<u32> end_{1};  // entry i ends the cuts of the i-th AND
  std::vector<u32> slots_;
  std::vector<Cut> cuts_a_, cuts_b_, found_;
};

class Merger {
 public:
  Merger(u32 num_pis, u64 max_ands, unsigned cuts_per_node)
      : graph_(Aig::with_inputs(num_pis)),
        slots_(table_size(2 * max_ands), 0),
        cuts_(num_pis, max_ands, cuts_per_node),
        use_cuts_(cuts_per_node > 0) {}

  // Adds every AND of `source`; returns its node -> literal map.
  std::vector<Lit> add(const Aig& source) {
    std::vector<Lit> map(source.num_nodes(), kLitFalse);
    const auto mapped = [&](Lit l) { return lit_not_cond(map[lit_id(l)], lit_is_complement(l)); };
    for (NodeId id = 1; id < source.first_and(); ++id) map[id] = make_lit(id);
    for (NodeId id = source.first_and(); id < source.num_nodes(); ++id) {
      map[id] = merge_and(mapped(source.fanin1[id]), mapped(source.fanin0[id]));
    }
    return map;
  }

  Aig take_graph() { return std::move(graph_); }

 private:
  // The literals whose product `literal` is. The result may point at the argument.
  std::span<const Lit> product(const Lit& literal) const {
    if (lit_is_complement(literal) || !graph_.is_and(lit_id(literal))) return {&literal, 1};
    const u32 index = lit_id(literal) - graph_.first_and();
    return std::span(products_).subspan(start_[index], start_[index + 1] - start_[index]);
  }

  std::span<const Lit> product(const Lit&&) const = delete;  // would dangle

  Lit merge_and(Lit a, Lit b) {
    if (a == kLitFalse || b == kLitFalse || a == lit_not(b)) return kLitFalse;
    if (a == kLitTrue || a == b) return b;
    if (b == kLitTrue) return a;

    const auto x = product(a);
    const auto y = product(b);
    literals_.resize(x.size() + y.size());
    literals_.erase(std::ranges::set_union(x, y, literals_.begin()).out, literals_.end());
    // Sorted, so a literal and its complement are neighbours.
    for (std::size_t i = 1; i < literals_.size(); ++i) {
      if (literals_[i] == lit_not(literals_[i - 1])) return kLitFalse;
    }

    const u64 mask = slots_.size() - 1;
    u64 slot = hash_literals(literals_) & mask;
    for (; slots_[slot] != 0; slot = (slot + 1) & mask) {
      const Lit other = make_lit(slots_[slot]);
      if (std::ranges::equal(product(other), literals_)) return other;
    }
    if (use_cuts_) {
      if (const Lit equal = cuts_.find(a, b); equal != kLitInvalid) return equal;
    }
    const Lit added = graph_.add_and(a, b);
    slots_[slot] = lit_id(added);
    products_.insert(products_.end(), literals_.begin(), literals_.end());
    start_.push_back(products_.size());
    if (use_cuts_) cuts_.add(lit_id(added));
    return added;
  }

  Aig graph_;
  std::vector<Lit> products_;   // the literal set of every AND, ascending
  std::vector<u64> start_{0};   // where the set of the i-th AND starts in products_
  std::vector<NodeId> slots_;   // hash table over the sets; 0 is empty
  std::vector<Lit> literals_;
  CutTable cuts_;
  bool use_cuts_;
};

std::vector<Lit> map_outputs(const Aig& source, const std::vector<Lit>& map) {
  std::vector<Lit> out;
  out.reserve(source.pos.size());
  for (Lit po : source.pos) out.push_back(lit_not_cond(map[lit_id(po)], lit_is_complement(po)));
  return out;
}

u64 value_of(const std::vector<u64>& values, Lit literal) {
  return values[lit_id(literal)] ^ (lit_is_complement(literal) ? ~u64{0} : u64{0});
}

// Fills in the ANDs of `g` from the inputs already in `values`.
void simulate(const Aig& g, std::vector<u64>& values) {
  for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) {
    values[id] = value_of(values, g.fanin0[id]) & value_of(values, g.fanin1[id]);
  }
}

}  // namespace

std::vector<u32> MergedPair::open_outputs() const {
  std::vector<u32> open;
  for (u32 i = 0; i < pos_a.size(); ++i) {
    if (pos_a[i] != pos_b[i]) open.push_back(i);
  }
  return open;
}

MergedPair merge_pair(const Aig& a, const Aig& b, unsigned cuts_per_node) {
  const u64 max_ands = u64{a.num_ands()} + b.num_ands();
  if (max_ands + a.num_pis + 1 >= kMaxNodeId || max_ands * cuts_per_node >= u64{1} << 32) {
    throw std::length_error("the two graphs together are too large");
  }
  Merger merger(a.num_pis, max_ands, cuts_per_node);
  MergedPair pair;
  pair.map_a = merger.add(a);
  pair.map_b = merger.add(b);
  pair.pos_a = map_outputs(a, pair.map_a);
  pair.pos_b = map_outputs(b, pair.map_b);
  pair.graph = merger.take_graph();
  return pair;
}

std::size_t count_mismatches(const Aig& source, const std::vector<Lit>& map, const Aig& merged) {
  u64 state = 88172645463325252ull;
  const auto random = [&] {
    state ^= state << 13;
    state ^= state >> 7;
    return state ^= state << 17;
  };
  std::size_t mismatches = 0;
  std::vector<u64> source_values(source.num_nodes(), 0);
  std::vector<u64> merged_values(merged.num_nodes(), 0);
  for (unsigned round = 0; round < 8; ++round) {
    for (NodeId id = 1; id < source.first_and(); ++id) {
      u64 word = random();
      // Some rounds favour 0 or 1, which reaches deeper into products and sums.
      if (round & 1) word &= random();
      if (round & 2) word |= random();
      if (round & 4) word ^= random() & random();
      source_values[id] = merged_values[id] = word;
    }
    simulate(source, source_values);
    simulate(merged, merged_values);
    for (NodeId id = 0; id < source.num_nodes(); ++id) {
      mismatches += source_values[id] != value_of(merged_values, map[id]);
    }
  }
  return mismatches;
}

Slices slice(const MergedPair& pair, const std::vector<u32>& open, unsigned k) {
  const Aig& graph = pair.graph;
  const u32 num_nodes = graph.num_nodes();

  // Which sides use each node: bit 0 for A, bit 1 for B.
  constexpr std::uint8_t kBothSides = 3;
  std::vector<std::uint8_t> sides(num_nodes, 0);
  for (u32 i : open) {
    sides[lit_id(pair.pos_a[i])] |= 1;
    sides[lit_id(pair.pos_b[i])] |= 2;
  }
  for (NodeId id = num_nodes; id-- > graph.first_and();) {
    sides[lit_id(graph.fanin0[id])] |= sides[id];
    sides[lit_id(graph.fanin1[id])] |= sides[id];
  }

  // Levels of shared logic between a node and the nearest one-sided node or open output above
  // it. Nodes up to k are kept; the ones just below become free inputs.
  constexpr std::uint8_t kUnreached = 255;
  std::vector<std::uint8_t> level(num_nodes, kUnreached);
  std::vector<bool> keep(num_nodes, false);
  for (u32 i : open) level[lit_id(pair.pos_a[i])] = level[lit_id(pair.pos_b[i])] = 0;
  for (NodeId id = num_nodes; id-- > graph.first_and();) {
    if (level[id] == kUnreached) continue;
    if (sides[id] != kBothSides) level[id] = 0;
    if (level[id] > k) continue;
    keep[id] = true;
    const auto below = static_cast<std::uint8_t>(level[id] + 1);
    for (Lit fanin : {graph.fanin0[id], graph.fanin1[id]}) {
      level[lit_id(fanin)] = std::min(level[lit_id(fanin)], below);
    }
  }

  // Both sides number the inputs the same way. The constant keeps literal 0.
  std::vector<Lit> input(num_nodes, kLitFalse);
  u32 num_inputs = 0;
  for (NodeId id = 1; id < num_nodes; ++id) {
    if (level[id] != kUnreached && !keep[id]) input[id] = make_lit(++num_inputs);
  }

  const auto one_side = [&](const std::vector<Lit>& pos) {
    std::vector<bool> used(num_nodes, false);
    for (u32 i : open) used[lit_id(pos[i])] = true;
    for (NodeId id = num_nodes; id-- > graph.first_and();) {
      if (used[id] && keep[id]) {
        used[lit_id(graph.fanin0[id])] = used[lit_id(graph.fanin1[id])] = true;
      }
    }
    Aig out = Aig::with_inputs(num_inputs);
    std::vector<Lit> map = input;
    const auto mapped = [&](Lit l) { return lit_not_cond(map[lit_id(l)], lit_is_complement(l)); };
    for (NodeId id = graph.first_and(); id < num_nodes; ++id) {
      if (used[id] && keep[id]) {
        map[id] = out.add_and(mapped(graph.fanin0[id]), mapped(graph.fanin1[id]));
      }
    }
    for (u32 i : open) out.add_po(mapped(pos[i]));
    return out;
  };
  return {one_side(pair.pos_a), one_side(pair.pos_b)};
}

}  // namespace aig::step_check
