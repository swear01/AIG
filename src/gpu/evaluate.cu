#include "gpu/evaluate.hpp"

#include <algorithm>
#include <memory>

#include "internal.cuh"
#include "rwr/rwr.hpp"

namespace aig::gpu {
namespace {

constexpr std::uint32_t kMffcCap = 48;
constexpr std::uint32_t kMaxLocal = rwr::kMaxSubgraphNodes;
constexpr NodeId kNone = 0xffffffffu;
using HashKey = unsigned long long;
constexpr HashKey kEmpty = ~HashKey{0};

struct HashView {
  HashKey* keys;
  NodeId* ids;
  std::size_t mask;

  __device__ static HashKey key(Lit a, Lit b) {
    return (static_cast<HashKey>(a) << 32) | b;
  }

  __device__ std::size_t slot(HashKey k) const {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return k & mask;
  }

  __device__ NodeId find(Lit a, Lit b) const {
    const auto k = key(a, b);
    for (auto s = slot(k); keys[s] != kEmpty; s = (s + 1) & mask) {
      if (keys[s] == k) return ids[s];
    }
    return kNone;
  }
};

__global__ void build_hash(AigView g, HashView hash) {
  const auto i = detail::thread_index();
  if (i >= g.node_count - g.first_and) return;
  const NodeId id = g.first_and + i;
  const Lit a = g.fanin0[id], b = g.fanin1[id];
  const auto key = HashView::key(min(a, b), max(a, b));
  for (auto s = hash.slot(key);; s = (s + 1) & hash.mask) {
    const auto prior = atomicCAS(&hash.keys[s], kEmpty, key);
    if (prior == kEmpty || prior == key) {
      atomicMin(&hash.ids[s], id);
      return;
    }
  }
}

constexpr std::size_t kPermOffset = rwr::kNumTruths;
constexpr std::size_t kClassOffset = kPermOffset + rwr::kNumPerms;
constexpr std::size_t kGraphOffset = kClassOffset + rwr::kNumClasses + 1;

struct LibraryView {
  const std::uint32_t* table;
  const std::uint32_t* nodes;
};

Status upload_library(detail::WordBuffer& buffer, std::uint32_t& graph_count, cudaStream_t stream) {
  std::vector<std::uint32_t> table(kGraphOffset), edges;
  for (std::uint32_t i = 0; i < rwr::kNumTruths; ++i) {
    const auto [cls, perm, phase] = rwr::npn_lookup(static_cast<std::uint16_t>(i));
    table[i] = cls | (std::uint32_t{perm} << 8) | (std::uint32_t{phase} << 16);
  }
  for (std::uint8_t i = 0; i < rwr::kNumPerms; ++i) {
    const auto& p = rwr::permutation(i);
    table[kPermOffset + i] = p[0] | (p[1] << 2) | (p[2] << 4) | (p[3] << 6);
  }
  for (std::uint32_t cls = 0; cls < rwr::kNumClasses; ++cls) {
    table[kClassOffset + cls] = table.size() - kGraphOffset;
    for (const auto& graph : rwr::class_subgraphs(static_cast<std::uint8_t>(cls))) {
      if (edges.size() > 0xffffu) return std::unexpected("GPU subgraph table offset exceeds 16 bits");
      table.push_back(static_cast<std::uint32_t>(edges.size()) |
                      (static_cast<std::uint32_t>(graph.nodes.size()) << 16) |
                      (std::uint32_t{graph.root} << 24));
      for (const auto& node : graph.nodes) edges.push_back(node.lit0 | (node.lit1 << 8));
    }
  }
  const auto count = table.size() - kGraphOffset;
  table[kClassOffset + rwr::kNumClasses] = count;
  table.insert(table.end(), edges.begin(), edges.end());
  if (auto status = buffer.reserve(table.size()); !status) return status;
  if (auto status = detail::copy_and_wait(buffer.data(), table.data(),
          table.size() * sizeof(table[0]), cudaMemcpyHostToDevice, stream); !status) return status;
  graph_count = count;
  return {};
}

struct EvalCut {
  NodeId leaves[kMaxCutLeaves];
  std::uint32_t size;
  std::uint32_t info;
  std::uint32_t truth;
};

__device__ EvalCut load_cut(CutView cuts, LibraryView lib, NodeId root, std::uint32_t slot) {
  EvalCut cut{};
  const auto index = std::size_t{slot} * cuts.node_count + root;
  const auto meta = cuts.metadata[index];
  cut.truth = meta & 0xffffu;
  cut.size = (meta >> 26) & 7u;
  cut.info = lib.table[cut.truth];
  for (std::uint32_t i = 0; i < cut.size; ++i) {
    cut.leaves[i] = cuts.leaves[(std::size_t{slot} * kMaxCutLeaves + i) * cuts.node_count + root];
  }
  return cut;
}

__device__ bool has_node(const NodeId* ids, std::uint32_t count, NodeId id) {
  for (std::uint32_t i = 0; i < count; ++i) {
    if (ids[i] == id) return true;
  }
  return false;
}

// Track only the refcounts touched by this cut. Fanout-one gates can
// immediately enter own without using the pending dereference list.
__device__ std::uint32_t compute_mffc(AigView g, AnalysisView a, NodeId root,
                                      const EvalCut& cut, NodeId* own) {
  struct Pending {
    NodeId id;
    std::uint32_t refs;
  };
  Pending pending[2 * kMffcCap];
  std::uint32_t count = 1, pending_count = 0;
  own[0] = root;
  for (std::uint32_t i = 0; i < count; ++i) {
    const NodeId node = own[i];
    const NodeId fanins[] = {g.fanin0[node] >> 1, g.fanin1[node] >> 1};
    for (const NodeId f : fanins) {
      if (f < g.first_and) continue;
      const auto refs = a.fanout[f];
      if (refs > 2 * kMffcCap || has_node(cut.leaves, cut.size, f)) continue;
      if (refs != 1) {
        std::uint32_t at = 0;
        while (at < pending_count && pending[at].id != f) ++at;
        if (at == pending_count) {
          pending[pending_count++] = {f, refs - 1};
          continue;
        }
        if (--pending[at].refs != 0) continue;
      }
      if (count == kMffcCap) return 0;
      own[count++] = f;
    }
  }
  return count;
}

struct Match {
  NodeId root;
  std::int32_t gain;
  std::uint32_t level;
  std::uint32_t slot;
  std::uint32_t sub;
};

struct PackedCandidate {
  Match match;
  Lit output;
  std::uint32_t own_count, prot_count, and_count;
  NodeId own[kMffcCap];
  NodeId prot[kMaxCutLeaves + kMaxLocal];
  Lit ands[2 * kMaxLocal];
};
static_assert(sizeof(PackedCandidate) % sizeof(std::uint32_t) == 0);

struct Trial {
  Lit output;
  std::int32_t cost;
  std::uint32_t level;
};

__device__ Lit leaf_output(const EvalCut& cut) {
  if (cut.size == 0) return cut.truth == 0xffffu;
  return (cut.leaves[0] << 1) | (cut.truth == 0x5555u);
}

template <bool Materialize>
__device__ Trial instantiate(AigView g, AnalysisView a, HashView hash, LibraryView lib,
                             const EvalCut& cut, NodeId root, const NodeId* own,
                             std::uint32_t own_count, std::uint32_t sub, std::int32_t budget,
                             PackedCandidate* out) {
  constexpr auto first = rwr::kSubgraphFirstNode;
  const auto perm = lib.table[kPermOffset + ((cut.info >> 8) & 0xffu)];
  const auto phase = cut.info >> 16;
  const auto rec = lib.table[kGraphOffset + lib.table[kClassOffset + (cut.info & 0xffu)] + sub];
  const auto* edges = lib.nodes + (rec & 0xffffu);
  const auto count = (rec >> 16) & 0xffu;
  Lit map[first + kMaxLocal];
  std::uint32_t levels[kMaxLocal];
  map[0] = 0;
  for (std::uint32_t i = 0; i < 4; ++i) {
    map[1 + i] = (cut.leaves[(perm >> (2 * i)) & 3u] << 1) ^ ((phase >> i) & 1u);
  }
  std::uint32_t local_count = 0;
  std::int32_t cost = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    const auto edge = edges[i];
    const Lit left = map[(edge & 0xffu) >> 1] ^ (edge & 1u);
    const Lit right = map[edge >> 9] ^ ((edge >> 8) & 1u);
    const Lit x = min(left, right), y = max(left, right);
    Lit formed;
    if (x == 0 || (x ^ 1u) == y) {
      formed = 0;
    } else if (x == 1 || x == y) {
      formed = y;
    } else {
      const NodeId hit = (y >> 1) < g.node_count ? hash.find(x, y) : kNone;
      if (hit == root) return {kLitInvalid, cost, 0};
      if (hit != kNone) {
        // An old MFFC hit costs one AND but can still enable later lookups.
        if (has_node(own, own_count, hit)) {
          if (++cost > budget) return {kLitInvalid, cost, 0};
        } else if constexpr (Materialize) {
          out->prot[out->prot_count++] = hit;
        }
        formed = hit << 1;
      } else {
        if (++cost > budget) return {kLitInvalid, cost, 0};
        if constexpr (Materialize) {
          out->ands[2 * local_count] = x;
          out->ands[2 * local_count + 1] = y;
        } else {
          const auto xid = x >> 1, yid = y >> 1;
          const auto lx = xid < g.node_count ? a.level[xid] : levels[xid - g.node_count];
          const auto ly = yid < g.node_count ? a.level[yid] : levels[yid - g.node_count];
          levels[local_count] = 1 + max(lx, ly);
        }
        formed = (g.node_count + local_count++) << 1;
      }
    }
    map[first + i] = formed;
  }
  if constexpr (Materialize) out->and_count = local_count;
  const auto output_lit = rec >> 24;
  const auto output = map[output_lit >> 1] ^ (output_lit & 1u) ^ ((phase >> 4) & 1u);
  if constexpr (Materialize) {
    return {output, cost, 0};
  } else {
    const auto id = output >> 1;
    return {output, cost, id < g.node_count ? a.level[id] : levels[id - g.node_count]};
  }
}

__global__ void evaluate_roots(AigView g, AnalysisView a, CutView cuts, HashView hash,
                               LibraryView lib, std::uint32_t max_depth, std::int32_t min_gain,
                               std::uint32_t* count, Match* matches) {
  const auto i = detail::thread_index();
  if (i >= g.node_count - g.first_and || *a.depth > max_depth) return;
  const auto root = g.first_and + i;
  if (a.fanout[root] == 0) return;

  Match best{root, min_gain, 0xffffffffu, 0, 0};
  const std::uint64_t limit = std::uint64_t{max_depth} + 1;
  NodeId own[kMffcCap];
  for (std::uint32_t slot = 0; slot < cuts.count[root]; ++slot) {
    const auto cut = load_cut(cuts, lib, root, slot);
    if (cut.size == 1 && cut.leaves[0] == root) continue;
    const auto cls = cut.info & 0xffu;
    const auto subs = lib.table[kClassOffset + cls + 1] - lib.table[kClassOffset + cls];
    if (cut.size >= 2 && subs == 0) continue;
    if ((cut.size == 0 && cut.truth != 0 && cut.truth != 0xffffu) ||
        (cut.size == 1 && cut.truth != 0xaaaau && cut.truth != 0x5555u)) continue;
    std::uint32_t ones = 0;
    for (std::uint32_t leaf = 0; leaf < cut.size; ++leaf) ones += a.fanout[cut.leaves[leaf]] == 1;
    if (ones > 2) continue;
    const auto nown = compute_mffc(g, a, root, cut, own);
    if (nown == 0 || static_cast<std::int32_t>(nown) < best.gain) continue;

    for (std::uint32_t s = 0; s < (cut.size < 2 ? 1u : subs); ++s) {
      const Trial trial = cut.size < 2
          ? Trial{leaf_output(cut), 0, a.level[leaf_output(cut) >> 1]}
          : instantiate<false>(g, a, hash, lib, cut, root, own, nown, s,
                               static_cast<std::int32_t>(nown) - best.gain, nullptr);
      if (trial.output == kLitInvalid || std::uint64_t{trial.level} + a.rev_level[root] > limit)
        continue;
      const auto gain = static_cast<std::int32_t>(nown) - trial.cost;
      if (gain > best.gain || (gain == best.gain && trial.level < best.level)) {
        best = {root, gain, trial.level, slot, s};
      }
    }
  }
  if (best.level != 0xffffffffu) matches[atomicAdd(count, 1u)] = best;
}

__global__ void materialize(AigView g, AnalysisView a, CutView cuts, HashView hash, LibraryView lib,
                            const Match* matches, std::uint32_t count, PackedCandidate* result) {
  const auto i = detail::thread_index();
  if (i >= count) return;
  const auto best = matches[i];
  auto& out = result[i];
  const auto cut = load_cut(cuts, lib, best.root, best.slot);
  out.match = best;
  out.own_count = compute_mffc(g, a, best.root, cut, out.own);
  out.prot_count = cut.size;
  out.and_count = 0;
  for (std::uint32_t k = 0; k < cut.size; ++k) out.prot[k] = cut.leaves[k];
  out.output = cut.size < 2 ? leaf_output(cut) :
      instantiate<true>(g, a, hash, lib, cut, best.root, out.own, out.own_count, best.sub,
                        kMaxLocal, &out).output;
}

RepRef ref(Lit lit, std::uint32_t node_count) {
  const auto id = lit_id(lit);
  return id < node_count ? RepRef::old_lit(lit) : RepRef::local(id - node_count, lit_is_complement(lit));
}

void unpack_candidate(const PackedCandidate& p, std::uint32_t node_count, Candidate& c) {
  c.root = p.match.root;
  c.gain = p.match.gain;
  c.new_level = p.match.level;
  c.cut_slot = static_cast<std::uint8_t>(p.match.slot);
  c.subgraph = static_cast<std::uint16_t>(p.match.sub);
  c.rep.roots = {c.root};
  c.rep.outputs = {ref(p.output, node_count)};
  c.rep.ands.resize(p.and_count);
  for (std::uint32_t k = 0; k < p.and_count; ++k) {
    c.rep.ands[k] = {ref(p.ands[2 * k], node_count), ref(p.ands[2 * k + 1], node_count)};
  }
  c.own.assign(p.own, p.own + p.own_count);
  std::ranges::sort(c.own);
  c.prot.assign(p.prot, p.prot + p.prot_count);
  std::ranges::sort(c.prot);
  c.prot.erase(std::unique(c.prot.begin(), c.prot.end()), c.prot.end());
}

}  // namespace

Status CandidateEvaluator::run(const DeviceAig& graph, const DeviceAnalysis& analysis,
                               const DeviceCutSet& cuts, std::uint32_t max_depth,
                               std::vector<Candidate>& out, bool allow_zero_gain, cudaStream_t stream) {
  const auto g = graph.view();
  if (!g.node_count || analysis.revision_ != graph.revision_ ||
      cuts.revision_ != graph.revision_ ||
      !analysis.view().node_count || !cuts.view().node_count) {
    return std::unexpected("GPU evaluation requires analysis and cuts of the current graph");
  }
  const auto n = g.node_count - g.first_and;
  if (!n) {
    out.clear();
    return {};
  }
  if (g.node_count > (kMaxNodeId >> 1)) {
    return std::unexpected("GPU candidate old node IDs exceed the replacement reference limit");
  }
  if (!library_graphs_) {
    if (auto status = upload_library(library_, library_graphs_, stream); !status) return status;
  }
  const LibraryView lib{library_.data(), library_.data() + kGraphOffset + library_graphs_};
  std::size_t cap = 16;
  while (cap < 2 * std::size_t{n}) cap *= 2;
  const auto hash_words = 3 * cap;
  if (auto status = hash_.reserve(hash_words); !status) return status;
  if (auto status = winners_.reserve(1 + std::size_t{n} * (sizeof(Match) / sizeof(std::uint32_t)));
      !status) return status;
  const HashView hash{reinterpret_cast<HashKey*>(hash_.data()), hash_.data() + 2 * cap, cap - 1};
  auto* count = winners_.data();
  auto* matches = reinterpret_cast<Match*>(count + 1);
  if (auto status = detail::check(cudaMemsetAsync(hash_.data(), 0xff,
          hash_words * sizeof(*hash_.data()), stream), "initialize GPU structural hash");
      !status) return status;
  if (auto status = detail::check(cudaMemsetAsync(count, 0, sizeof(*count), stream),
                                  "initialize GPU candidate count"); !status) return status;
  using detail::blocks;
  using detail::kBlockSize;
  build_hash<<<blocks(n), kBlockSize, 0, stream>>>(g, hash);
  if (auto status = detail::check(cudaGetLastError(), "build_hash"); !status) return status;
  evaluate_roots<<<blocks(n), kBlockSize, 0, stream>>>(g, analysis.view(), cuts.view(), hash, lib,
      max_depth, allow_zero_gain ? 0 : 1, count, matches);
  if (auto status = detail::check(cudaGetLastError(), "evaluate_roots"); !status) return status;

  std::uint32_t size;
  if (auto status = detail::copy_and_wait(&size, count, sizeof(size), cudaMemcpyDeviceToHost, stream);
      !status) return status;
  if (size == 0) {
    out.clear();
    return {};
  }
  const auto bytes = std::size_t{size} * sizeof(PackedCandidate);
  if (auto status = results_.reserve(bytes / sizeof(std::uint32_t)); !status) return status;
  auto* result = reinterpret_cast<PackedCandidate*>(results_.data());
  // Readback includes each record's unused tail.
  if (auto status = detail::check(cudaMemsetAsync(result, 0, bytes, stream),
                                  "initialize GPU candidate records"); !status) return status;
  materialize<<<blocks(size), kBlockSize, 0, stream>>>(g, analysis.view(), cuts.view(), hash, lib,
      matches, size, result);
  if (auto status = detail::check(cudaGetLastError(), "materialize"); !status) return status;
  const auto host = std::make_unique_for_overwrite<PackedCandidate[]>(size);
  if (auto status = detail::copy_and_wait(host.get(), result, bytes, cudaMemcpyDeviceToHost, stream);
      !status) return status;

  out.resize(size);
  for (std::uint32_t i = 0; i < size; ++i) unpack_candidate(host[i], g.node_count, out[i]);
  return {};
}

}  // namespace aig::gpu
