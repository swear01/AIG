#include "aig/canon.hpp"

#include <algorithm>
#include <bit>
#include <format>
#include <limits>

namespace aig {

namespace {

constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint64_t kEmptyKey = std::numeric_limits<std::uint64_t>::max();

Error rep_error(std::string message) {
  return Error{ErrorCode::kInvalidReplacement, std::move(message)};
}

}  // namespace

Result<void> Canonicalizer::validate(const Aig& g,
                                     std::span<const Replacement> reps) {
  const NodeId n = g.num_nodes();
  root_of_.assign(n, kNone);
  root_out_.assign(n, 0);
  local_base_.assign(reps.size() + 1, 0);
  for (std::size_t r = 0; r < reps.size(); ++r) {
    local_base_[r + 1] = local_base_[r] + static_cast<std::uint32_t>(reps[r].ands.size());
  }
  if (std::uint64_t{n} + local_base_.back() > kMaxNodeId) {
    return std::unexpected(
        Error{ErrorCode::kLimit, "replacements exceed the node limit"});
  }
  local_key_.assign(local_base_.back(), kNone);
  emit_.clear();

  std::vector<std::uint32_t> stack;
  std::vector<std::uint32_t> seen;  // per-output visit stamp for local ANDs
  for (std::size_t r = 0; r < reps.size(); ++r) {
    const Replacement& rep = reps[r];
    if (rep.roots.empty() || rep.roots.size() != rep.outputs.size()) {
      return std::unexpected(rep_error(std::format(
          "replacement {} needs one output per root and at least one root", r)));
    }
    const auto nl = static_cast<std::uint32_t>(rep.ands.size());
    auto check_ref = [&](RepRef ref, std::uint32_t local_limit) -> bool {
      return ref.is_local() ? ref.index() < local_limit : ref.index() < n;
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
      if (!check_ref(rep.outputs[i], nl)) {
        return std::unexpected(rep_error(std::format(
            "replacement {} output {} has an invalid reference", r, i)));
      }
    }
    // Walk each root's output cone: assign each local AND its earliest root
    // and require every old node in the cone to be below that root.
    seen.assign(nl, kNone);
    for (std::size_t i = 0; i < rep.roots.size(); ++i) {
      const NodeId root = rep.roots[i];
      const auto stamp = static_cast<std::uint32_t>(i);
      stack.assign(1, rep.outputs[i].raw());
      while (!stack.empty()) {
        const RepRef ref = std::bit_cast<RepRef>(stack.back());
        stack.pop_back();
        if (!ref.is_local()) {
          if (ref.index() >= root) {
            return std::unexpected(rep_error(std::format(
                "replacement {} root {} uses old node {} that is not below it",
                r, root, ref.index())));
          }
          continue;
        }
        const std::uint32_t k = ref.index();
        if (seen[k] == stamp) continue;
        seen[k] = stamp;
        std::uint32_t& key = local_key_[local_base_[r] + k];
        key = std::min(key, root);
        stack.push_back(rep.ands[k][0].raw());
        stack.push_back(rep.ands[k][1].raw());
      }
    }
    for (std::uint32_t k = 0; k < nl; ++k) {
      const std::uint32_t key = local_key_[local_base_[r] + k];
      if (key != kNone) emit_.push_back({key, static_cast<std::uint32_t>(r), k});
    }
  }
  std::ranges::sort(emit_);
  return {};
}

void Canonicalizer::hash_reset(std::size_t expected) {
  const std::size_t cap = std::bit_ceil(std::max<std::size_t>(16, expected * 2));
  table_keys_.assign(cap, kEmptyKey);
  table_vals_.resize(cap);
  table_mask_ = cap - 1;
  table_size_ = 0;
}

Lit Canonicalizer::hash_and(Lit a, Lit b) {
  if (a > b) std::swap(a, b);
  if (a == kLitFalse) return kLitFalse;
  if (a == kLitTrue) return b;
  if (a == b) return a;
  if (lit_id(a) == lit_id(b)) return kLitFalse;
  const std::uint64_t key = (std::uint64_t{a} << 32) | b;
  std::uint64_t slot = (key * 0x9E3779B97F4A7C15ull) >> 20;
  for (;; ++slot) {
    slot &= table_mask_;
    if (table_keys_[slot] == key) return table_vals_[slot];
    if (table_keys_[slot] == kEmptyKey) break;
  }
  const Lit lit = make_lit(static_cast<NodeId>(tmp0_.size()));
  tmp0_.push_back(a);
  tmp1_.push_back(b);
  table_keys_[slot] = key;
  table_vals_[slot] = lit;
  if (++table_size_ * 2 > table_keys_.size()) {
    // Grow; only reachable when replacements add more ANDs than expected.
    std::vector<std::uint64_t> keys = std::move(table_keys_);
    std::vector<Lit> vals = std::move(table_vals_);
    const std::size_t cap = keys.size() * 2;
    table_keys_.assign(cap, kEmptyKey);
    table_vals_.resize(cap);
    table_mask_ = cap - 1;
    for (std::size_t s = 0; s < keys.size(); ++s) {
      if (keys[s] == kEmptyKey) continue;
      std::uint64_t t = (keys[s] * 0x9E3779B97F4A7C15ull) >> 20;
      for (;; ++t) {
        t &= table_mask_;
        if (table_keys_[t] == kEmptyKey) break;
      }
      table_keys_[t] = keys[s];
      table_vals_[t] = vals[s];
    }
  }
  return lit;
}

Lit Canonicalizer::resolve(RepRef ref, std::span<const Lit> local) const {
  const Lit base = ref.is_local() ? local[ref.index()] : old_map_[ref.index()];
  return lit_not_cond(base, ref.is_complement());
}

Result<Aig> Canonicalizer::run(const Aig& g, std::span<const Replacement> reps) {
  if (auto ok = check_topological(g); !ok) return std::unexpected(ok.error());
  if (auto ok = validate(g, reps); !ok) return std::unexpected(ok.error());

  const NodeId n = g.num_nodes();
  const std::size_t pis_end = std::size_t{g.num_pis} + 1;
  tmp0_.assign(pis_end, 0);
  tmp1_.assign(pis_end, 0);
  tmp0_.reserve(std::size_t{n} + local_base_.back());
  tmp1_.reserve(std::size_t{n} + local_base_.back());
  hash_reset(std::size_t{g.num_ands()} + local_base_.back());
  old_map_.resize(n);
  for (NodeId id = 0; id < pis_end; ++id) old_map_[id] = make_lit(id);
  local_lit_.assign(local_base_.back(), kLitInvalid);

  std::size_t e = 0;
  for (NodeId id = g.first_and(); id < n; ++id) {
    for (; e < emit_.size() && emit_[e][0] == id; ++e) {
      const auto [root, r, k] = emit_[e];
      const Replacement& rep = reps[r];
      const std::span<const Lit> locals(local_lit_.data() + local_base_[r],
                                        rep.ands.size());
      local_lit_[local_base_[r] + k] =
          hash_and(resolve(rep.ands[k][0], locals), resolve(rep.ands[k][1], locals));
    }
    if (const std::uint32_t r = root_of_[id]; r != kNone) {
      const Replacement& rep = reps[r];
      const std::span<const Lit> locals(local_lit_.data() + local_base_[r],
                                        rep.ands.size());
      old_map_[id] = resolve(rep.outputs[root_out_[id]], locals);
    } else {
      const Lit a = g.fanin0[id];
      const Lit b = g.fanin1[id];
      old_map_[id] = hash_and(lit_not_cond(old_map_[lit_id(a)], lit_is_complement(a)),
                              lit_not_cond(old_map_[lit_id(b)], lit_is_complement(b)));
    }
  }

  // Mark from the POs, then number the live ANDs in key order.
  const auto tmp_n = static_cast<NodeId>(tmp0_.size());
  new_id_.assign(tmp_n, kNone);
  for (NodeId id = 0; id < pis_end; ++id) new_id_[id] = id;
  std::vector<char> live(tmp_n, 0);
  auto tmp_of = [&](Lit old) {
    return lit_not_cond(old_map_[lit_id(old)], lit_is_complement(old));
  };
  for (Lit po : g.pos) live[lit_id(tmp_of(po))] = 1;
  for (NodeId t = tmp_n; t-- > pis_end;) {
    if (!live[t]) continue;
    live[lit_id(tmp0_[t])] = 1;
    live[lit_id(tmp1_[t])] = 1;
  }
  Aig out = Aig::with_inputs(g.num_pis);
  auto remap = [&](Lit t) { return make_lit(new_id_[lit_id(t)], lit_is_complement(t)); };
  for (NodeId t = static_cast<NodeId>(pis_end); t < tmp_n; ++t) {
    if (!live[t]) continue;
    new_id_[t] = out.num_nodes();
    out.add_and(remap(tmp0_[t]), remap(tmp1_[t]));
  }
  out.pos.reserve(g.pos.size());
  for (Lit po : g.pos) out.add_po(remap(tmp_of(po)));

  old_to_new_.resize(n);
  for (NodeId id = 0; id < n; ++id) {
    const Lit t = old_map_[id];
    old_to_new_[id] = new_id_[lit_id(t)] == kNone ? kLitInvalid : remap(t);
  }
  return out;
}

Result<Aig> canonicalize(const Aig& g, std::span<const Replacement> replacements) {
  Canonicalizer c;
  return c.run(g, replacements);
}

}  // namespace aig
