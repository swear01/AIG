#include "aig/canon.hpp"

#include <algorithm>
#include <bit>
#include <exception>
#include <format>
#include <limits>

namespace aig {

namespace {

constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
constexpr Lit kInProgress = 0xfffffffeu;  // old_map_ marker, never a valid literal

Error rep_error(std::string message) {
  return Error{ErrorCode::kInvalidReplacement, std::move(message)};
}

template <class V>
void release(V& v) {
  V().swap(v);
}

}  // namespace

Result<void> Canonicalizer::validate(const Aig& g, Replacements reps) {
  const NodeId n = g.num_nodes();
  if (!reps.empty()) {
    root_of_.assign(n, kNone);
    root_out_.resize(n);
  } else {
    // No replacements: the per-node tables are never read.
    release(root_of_);
    release(root_out_);
  }
  local_base_.assign(reps.size() + 1, 0);
  rep_fast_.assign(reps.size(), 0);
  // RepRef packs its index in 30 bits.
  constexpr std::uint64_t kMaxRepIndex = 0x3fffffffu;
  std::uint64_t total_local = 0;
  for (std::size_t r = 0; r < reps.size(); ++r) {
    total_local += reps[r].get().ands.size();
    if (total_local > kMaxRepIndex) break;
    local_base_[r + 1] = static_cast<std::uint32_t>(total_local);
  }
  if ((!reps.empty() && n > kMaxRepIndex) || total_local > kMaxRepIndex ||
      std::uint64_t{n} + total_local > kMaxNodeId) {
    return std::unexpected(
        Error{ErrorCode::kLimit, "replacements exceed the node limit"});
  }

  for (std::size_t r = 0; r < reps.size(); ++r) {
    const Replacement& rep = reps[r];
    if (rep.roots.empty() || rep.roots.size() != rep.outputs.size()) {
      return std::unexpected(rep_error(std::format(
          "replacement {} needs one output per root and at least one root", r)));
    }
    for (std::size_t i = 0; i < rep.roots.size(); ++i) {
      const NodeId root = rep.roots[i];
      if (!g.is_and(root)) {
        return std::unexpected(
            rep_error(std::format("replacement {} root {} is not an AND", r, root)));
      }
      if (root_of_[root] != kNone) {
        return std::unexpected(
            rep_error(std::format("node {} is replaced more than once", root)));
      }
      root_of_[root] = static_cast<std::uint32_t>(r);
      root_out_[root] = static_cast<std::uint32_t>(i);
    }
  }
  // References: in range, locals only backwards, and never to a root of the
  // same replacement. Other old nodes may have any ID; cycles through them
  // are resolved in run().
  for (std::size_t r = 0; r < reps.size(); ++r) {
    const Replacement& rep = reps[r];
    const auto nl = static_cast<std::uint32_t>(rep.ands.size());
    // In the fast path every old reference is below the (single) root, so the
    // scan has already built it.
    bool fast = rep.roots.size() == 1;
    auto check_ref = [&](RepRef ref, std::uint32_t local_limit) -> bool {
      if (ref.is_local()) return ref.index() < local_limit;
      if (ref.index() >= n || root_of_[ref.index()] == r) return false;
      if (ref.index() > rep.roots[0]) fast = false;
      return true;
    };
    for (std::uint32_t k = 0; k < nl; ++k) {
      for (RepRef ref : rep.ands[k]) {
        if (!check_ref(ref, k)) {
          return std::unexpected(rep_error(std::format(
              "replacement {} AND {} has an invalid reference", r, k)));
        }
      }
    }
    for (std::size_t i = 0; i < rep.roots.size(); ++i) {
      if (!check_ref(rep.outputs[i], nl)) {
        return std::unexpected(rep_error(std::format(
            "replacement {} output {} has an invalid reference", r, i)));
      }
    }
    rep_fast_[r] = fast;
  }
  return {};
}

void Canonicalizer::hash_reset(std::size_t expected) {
  // At least twice the insertions (expected bounds them), so the table never
  // exceeds half load. expected <= 2^31 keeps bit_ceil in range on 64-bit.
  const std::size_t cap = std::bit_ceil(std::max<std::size_t>(16, expected * 2));
  table_.assign(cap, 0);
  table_mask_ = cap - 1;
}

Lit Canonicalizer::hash_and(Lit a, Lit b) {
  if (a > b) std::swap(a, b);
  if (a == kLitFalse) return kLitFalse;
  if (a == kLitTrue) return b;
  if (a == b) return a;
  if (lit_id(a) == lit_id(b)) return kLitFalse;
  const std::uint64_t key = (std::uint64_t{a} << 32) | b;
  std::uint64_t hash = (key ^ (key >> 33)) * 0xff51afd7ed558ccdULL;
  hash ^= hash >> 33;
  // A nonzero AND index fits under the slot mask. Store the hash tag in
  // the unused bits, and check both fanins before accepting a tag match.
  const auto index_mask = static_cast<std::uint32_t>(table_mask_);
  const std::uint32_t tag = static_cast<std::uint32_t>(hash >> 32) & ~index_mask;
  std::size_t slot = hash & table_mask_;
  while (const std::uint32_t entry = table_[slot]) {
    if ((entry & ~index_mask) == tag) {
      const NodeId id = first_and_ + (entry & index_mask) - 1;
      if (tmp0_[id] == a && tmp1_[id] == b) return make_lit(id);
    }
    slot = (slot + 1) & table_mask_;
  }
  const NodeId id = static_cast<NodeId>(tmp0_.size());
  tmp0_.push_back(a);
  tmp1_.push_back(b);
  table_[slot] = tag | (id - first_and_ + 1);
  return make_lit(id);
}

Lit Canonicalizer::resolve(RepRef ref, std::span<const Lit> local) const {
  const Lit base = ref.is_local() ? local[ref.index()] : old_map_[ref.index()];
  return lit_not_cond(base, ref.is_complement());
}

// Builds old node `start` (a root whose replacement reads an old node above
// it, or any root of a multi-root replacement) and everything it depends on
// that is not built yet, in dependency order. A dependency cycle across
// replacements (A reuses a node that needs B's new output, B reuses one that
// needs A's) is broken by dropping a replaced root on the cycle: it keeps
// its old structure.
void Canonicalizer::build_deps(const Aig& g, Replacements reps, NodeId start) {
  auto& st = frames_;
  st.clear();
  st.push_back({start, 0, false, false});
  NodeId hit = 0;  // old node reached again while still on the path

  // Pushes the dependency `ref` (of replacement r) unless it is built.
  // Returns false when it closes a cycle.
  auto want = [&](RepRef ref, std::uint32_t r) -> bool {
    if (ref.is_local()) {
      if (local_lit_[local_base_[r] + ref.index()] == kLitInvalid)
        st.push_back({ref.index(), r, true, false});
      return true;
    }
    const Lit m = old_map_[ref.index()];
    if (m == kInProgress) {
      hit = ref.index();
      return false;
    }
    if (m == kLitInvalid) st.push_back({ref.index(), 0, false, false});
    return true;
  };

  while (!st.empty()) {
    const std::size_t top = st.size() - 1;
    const Frame f = st[top];
    bool ok = true;
    if (f.is_local) {
      const std::uint32_t gid = local_base_[f.rep] + f.id;
      if (local_lit_[gid] != kLitInvalid) { st.pop_back(); continue; }
      const Replacement& rep = reps[f.rep];
      if (!f.expanded) {
        st[top].expanded = true;
        for (RepRef ref : rep.ands[f.id]) ok = ok && want(ref, f.rep);
      } else {
        const std::span<const Lit> locals(local_lit_.data() + local_base_[f.rep], rep.ands.size());
        local_lit_[gid] = hash_and(resolve(rep.ands[f.id][0], locals), resolve(rep.ands[f.id][1], locals));
        st.pop_back();
      }
    } else {
      const NodeId id = f.id;
      const std::uint32_t r = root_of_[id];
      if (!f.expanded) {
        if (old_map_[id] != kLitInvalid) {  // built meanwhile, or in progress
          if (old_map_[id] == kInProgress) { hit = id; ok = false; }
          else st.pop_back();
        } else {
          st[top].expanded = true;
          old_map_[id] = kInProgress;
          if (r != kNone) {
            ok = want(reps[r].get().outputs[root_out_[id]], r);
          } else {
            ok = want(RepRef::old_lit(g.fanin0[id]), 0);
            ok = ok && want(RepRef::old_lit(g.fanin1[id]), 0);
          }
        }
      } else if (r != kNone) {
        const Replacement& rep = reps[r];
        const std::span<const Lit> locals(local_lit_.data() + local_base_[r], rep.ands.size());
        old_map_[id] = resolve(rep.outputs[root_out_[id]], locals);
        st.pop_back();
      } else {
        const Lit a = g.fanin0[id], b = g.fanin1[id];
        old_map_[id] = hash_and(lit_not_cond(old_map_[lit_id(a)], lit_is_complement(a)),
                                lit_not_cond(old_map_[lit_id(b)], lit_is_complement(b)));
        st.pop_back();
      }
    }
    if (ok) continue;

    // The expanded frames from `hit` up to the top form the cycle. At least
    // one is a replaced root (the old graph alone is acyclic). Drop the
    // topmost one: reset every expanded frame above it and rebuild it as a
    // plain node.
    std::size_t pos = st.size();
    NodeId root = kNone;
    while (pos-- > 0) {
      const Frame& c = st[pos];
      if (!c.expanded) continue;
      if (!c.is_local && root_of_[c.id] != kNone) {
        root = c.id;
        break;
      }
      if (!c.is_local && c.id == hit) break;
    }
    if (root == kNone) std::terminate();  // impossible: the old graph is acyclic
    for (std::size_t i = pos; i < st.size(); ++i) {
      if (!st[i].is_local && st[i].expanded) old_map_[st[i].id] = kLitInvalid;
    }
    st.resize(pos);
    root_of_[root] = kNone;
    dropped_roots_.push_back(root);
    st.push_back({root, 0, false, false});
  }
}

Result<Aig> Canonicalizer::run(const Aig& g, std::span<const Replacement> reps) {
  std::vector<std::reference_wrapper<const Replacement>> refs;
  refs.reserve(reps.size());
  for (const auto& rep : reps) refs.emplace_back(rep);
  return run_selected(g, refs);
}

Result<Aig> Canonicalizer::run_selected(const Aig& g, Replacements reps) {
  dropped_roots_.clear();
  if (auto ok = check_topological(g); !ok) return std::unexpected(ok.error());
  if (auto ok = validate(g, reps); !ok) return std::unexpected(ok.error());
  scan(g, reps);
  return finish(g.num_pis, g.pos, g.num_nodes());
}

Result<Aig> Canonicalizer::run_consuming(Aig&& g) {
  dropped_roots_.clear();
  if (auto ok = check_topological(g); !ok) return std::unexpected(ok.error());
  if (auto ok = validate(g, {}); !ok) return std::unexpected(ok.error());
  scan(g, {});
  const std::uint32_t num_pis = g.num_pis;
  const NodeId n = g.num_nodes();
  std::vector<Lit> pos = std::move(g.pos);
  release(g.fanin0);
  release(g.fanin1);
  return finish(num_pis, pos, n);
}

void Canonicalizer::begin_stream(std::uint32_t num_pis, std::uint32_t num_ands) {
  dropped_roots_.clear();
  const NodeId n = 1 + num_pis + num_ands;
  release(root_of_);
  release(root_out_);
  local_base_.assign(1, 0);
  rep_fast_.clear();
  release(local_lit_);
  first_and_ = 1 + num_pis;
  tmp0_.assign(first_and_, 0);
  tmp1_.assign(first_and_, 0);
  tmp0_.reserve(n);
  tmp1_.reserve(n);
  hash_reset(num_ands);
  old_map_.assign(n, kLitInvalid);
  for (NodeId id = 0; id < first_and_; ++id) old_map_[id] = make_lit(id);
  stream_next_ = first_and_;
}

void Canonicalizer::stream_and(Lit a, Lit b) {
  old_map_[stream_next_++] =
      hash_and(lit_not_cond(old_map_[lit_id(a)], lit_is_complement(a)),
               lit_not_cond(old_map_[lit_id(b)], lit_is_complement(b)));
}

Result<Aig> Canonicalizer::finish_stream(std::uint32_t num_pis, std::span<const Lit> pos) {
  return finish(num_pis, pos, stream_next_);
}

void Canonicalizer::scan(const Aig& g, Replacements reps) {
  const NodeId n = g.num_nodes();
  const NodeId pis_end = g.first_and();

  first_and_ = pis_end;
  tmp0_.assign(pis_end, 0);
  tmp1_.assign(pis_end, 0);
  tmp0_.reserve(std::size_t{n} + local_base_.back());
  tmp1_.reserve(std::size_t{n} + local_base_.back());
  hash_reset(std::size_t{g.num_ands()} + local_base_.back());
  old_map_.assign(n, kLitInvalid);
  for (NodeId id = 0; id < pis_end; ++id) old_map_[id] = make_lit(id);
  local_lit_.assign(local_base_.back(), kLitInvalid);

  // Old nodes are scanned in ID order, which builds every fanin and every old
  // node a replacement reads below its root. Roots that read higher nodes
  // are built on demand by build_deps; the scan then skips what is done.
  for (NodeId id = g.first_and(); id < n; ++id) {
    if (old_map_[id] != kLitInvalid) continue;
    const std::uint32_t r = reps.empty() ? kNone : root_of_[id];
    if (r == kNone) {
      const Lit a = g.fanin0[id];
      const Lit b = g.fanin1[id];
      old_map_[id] = hash_and(lit_not_cond(old_map_[lit_id(a)], lit_is_complement(a)),
                              lit_not_cond(old_map_[lit_id(b)], lit_is_complement(b)));
    } else if (rep_fast_[r]) {
      const Replacement& rep = reps[r];
      Lit* locals = local_lit_.data() + local_base_[r];
      const std::span<const Lit> view(locals, rep.ands.size());
      for (std::size_t k = 0; k < rep.ands.size(); ++k) {
        locals[k] = hash_and(resolve(rep.ands[k][0], view), resolve(rep.ands[k][1], view));
      }
      old_map_[id] = resolve(rep.outputs[0], view);
    } else {
      build_deps(g, reps, id);
    }
  }
}

Result<Aig> Canonicalizer::finish(std::uint32_t num_pis, std::span<const Lit> pos, NodeId n) {
  const NodeId pis_end = 1 + num_pis;
  auto tmp_of = [&](Lit old) {
    return lit_not_cond(old_map_[lit_id(old)], lit_is_complement(old));
  };
  // One-shot runs keep neither the hash table nor, below, the node map.
  if (!track_map_) release(table_);
  std::vector<Lit> tmp_pos;
  tmp_pos.reserve(pos.size());
  for (Lit po : pos) tmp_pos.push_back(tmp_of(po));
  if (!track_map_) release(old_map_);

  // Mark from the POs using the ID buffer, then number the live ANDs.
  const auto tmp_n = static_cast<NodeId>(tmp0_.size());
  new_id_.assign(tmp_n, kNone);
  for (Lit t : tmp_pos) new_id_[lit_id(t)] = 0;
  std::size_t live_nodes = pis_end;
  for (NodeId t = tmp_n; t-- > pis_end;) {
    if (new_id_[t] == kNone) continue;
    new_id_[lit_id(tmp0_[t])] = 0;
    new_id_[lit_id(tmp1_[t])] = 0;
    ++live_nodes;
  }
  Aig out = Aig::with_inputs(num_pis);
  out.fanin0.reserve(live_nodes);
  out.fanin1.reserve(live_nodes);
  for (NodeId id = 0; id < pis_end; ++id) new_id_[id] = id;
  auto remap = [&](Lit t) { return make_lit(new_id_[lit_id(t)], lit_is_complement(t)); };
  for (NodeId t = pis_end; t < tmp_n; ++t) {
    if (new_id_[t] == kNone) continue;
    new_id_[t] = out.num_nodes();
    out.fanin0.push_back(remap(tmp0_[t]));
    out.fanin1.push_back(remap(tmp1_[t]));
  }
  out.pos.reserve(pos.size());
  for (Lit t : tmp_pos) out.add_po(remap(t));

  if (track_map_) {
    old_to_new_.resize(n);
    for (NodeId id = 0; id < n; ++id) {
      const Lit t = old_map_[id];
      old_to_new_[id] = new_id_[lit_id(t)] == kNone ? kLitInvalid : remap(t);
    }
  } else {
    release(tmp0_);
    release(tmp1_);
    release(new_id_);
  }
  return out;
}

Result<Aig> canonicalize(const Aig& g, std::span<const Replacement> replacements) {
  Canonicalizer c;
  c.keep_old_to_new(false);
  return c.run(g, replacements);
}

Result<Aig> canonicalize(Aig&& g) {
  Canonicalizer c;
  c.keep_old_to_new(false);
  return c.run_consuming(std::move(g));
}

}  // namespace aig
