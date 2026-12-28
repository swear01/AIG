// Commit for narrow, deep graphs, included beside the shared CUDA commit
// helpers. Every dependency chain here is too long for a tile walk, so the
// batch is built without an order and levels are ranked afterwards.

inline constexpr unsigned kBudgetIterations = 64;

__device__ std::uint32_t budget_cap(Build b, NodeId id) {
  const auto dist = b.analysis.rev_level[id] - 1;
  const auto cap = b.bound >= dist ? min(b.bound - dist, b.capacity) : 0;
  return max(b.analysis.level[id], cap);
}

// Calls visit(id, cap) for every level cap this node puts on a lower ID: its
// original fanins always, in case a cycle restores them, and the leaves of
// its replacement while that replacement is kept.
template <class Visit>
__device__ void budget_caps(Build b, NodeId root, std::uint32_t limit, Visit visit) {
  const auto constrain = [&](NodeId id, std::uint32_t cap) {
    if (id >= b.graph.first_and && id < root) visit(id, cap);
  };
  const auto fanin_limit = limit ? limit - 1 : 0;
  constrain(b.graph.fanin0[root] >> 1, fanin_limit);
  constrain(b.graph.fanin1[root] >> 1, fanin_limit);
  const auto* rep = replacement(b, root);
  if (!rep || b.dense[root] == kBudgetRejected) return;
  std::uint32_t local[rwr::kMaxSubgraphNodes];
  for (unsigned i = 0; i < rep->and_count; ++i) local[i] = kWaiting;
  const auto require = [&](Lit lit, std::uint32_t cap) {
    const auto id = lit >> 1;
    if (id < b.graph.node_count) {
      constrain(id, cap);
    } else {
      auto& need = local[id - b.graph.node_count];
      need = min(need, cap);
    }
  };
  require(rep->output, limit);
  for (unsigned i = rep->and_count; i-- > 0;) {
    if (local[i] == kWaiting) continue;
    const auto cap = local[i] ? local[i] - 1 : 0;
    require(rep->ands[2 * i], cap);
    require(rep->ands[2 * i + 1], cap);
  }
}

__global__ void reset_budget(Build b, bool keep_all) {
  const auto root = b.graph.first_and + thread_index();
  if (root == b.graph.first_and) b.state->signal[0] = b.state->signal[1] = 0;
  if (!*b.selected.count || root >= b.graph.node_count) return;
  b.required[root] = budget_cap(b, root);
  if (keep_all) b.dense[root] = 0;
}

// Offer every cap to its target and note whether any target still exceeds one.
__global__ void select_budget(Build b, RankWord* links) {
  const auto root = b.graph.first_and + thread_index();
  if (!*b.selected.count || root >= b.graph.node_count) return;
  budget_caps(b, root, b.required[root], [&](NodeId id, std::uint32_t cap) {
    if (cap < b.required[id]) b.state->signal[0] = 1;
    atomicMax(links + id, (RankWord{~cap} << 32) | root);
  });
}

// Keep the tightest offer as a link to its source with the level distance.
// A node whose own cap is strictly tighter starts a chain. An offer equal to
// the cap is an edge without slack: linking through it lets a cap lowered at
// the top of a critical path reach the whole path in one jump.
__global__ void link_budget(Build b, RankWord* links) {
  const auto id = thread_index();
  if (id == 0) b.state->signal[0] = 0;  // read by the host; the next select sets it again
  if (!*b.selected.count || id >= b.graph.node_count) return;
  const auto key = links[id];
  const auto cap = ~static_cast<std::uint32_t>(key >> 32);
  const auto source = static_cast<NodeId>(key);
  links[id] = !key || id < b.graph.first_and || cap > budget_cap(b, id)
      ? RankWord{id} << 32 : (RankWord{source} << 32) | (b.required[source] - cap);
}

// A chain gives the cap of its start minus the summed distances. Links only
// lead to higher IDs, and any value read on the way is a valid upper bound.
// Threads start roughly in index order, so the highest IDs go first: the
// chains above a node are then already short when it follows them.
__global__ void jump_budget(Build b, RankWord* links) {
  const auto index = thread_index();
  if (!*b.selected.count || index >= b.graph.node_count - b.graph.first_and) return;
  const auto id = b.graph.node_count - 1 - index;
  auto word = RankAtomic(links[id]).load(cuda::memory_order_relaxed);
  for (;;) {
    const auto parent = static_cast<NodeId>(word >> 32);
    const auto next = RankAtomic(links[parent]).load(cuda::memory_order_relaxed);
    const auto grand = static_cast<NodeId>(next >> 32);
    if (grand == parent) break;
    const auto distance = min(std::uint64_t{static_cast<std::uint32_t>(word)} +
                              static_cast<std::uint32_t>(next), std::uint64_t{kWaiting});
    word = (RankWord{grand} << 32) | distance;
    RankAtomic(links[id]).store(word, cuda::memory_order_relaxed);
  }
  const auto start = Atomic(b.required[static_cast<NodeId>(word >> 32)])
                         .load(cuda::memory_order_relaxed);
  const auto distance = static_cast<std::uint32_t>(word);
  atomicMin(b.required + id, start > distance ? start - distance : 0u);
}

// One thread walks a window of IDs downward and applies each cap in place.
__global__ void sweep_budget(Build b, std::uint32_t shift) {
  if (!*b.selected.count) return;
  const std::uint64_t base = std::uint64_t{b.graph.first_and} +
                             std::uint64_t{thread_index()} * kRankWindow;
  const std::uint64_t begin = base > shift + b.graph.first_and ? base - shift : b.graph.first_and;
  const std::uint64_t end = min(base + kRankWindow - shift, std::uint64_t{b.graph.node_count});
  if (begin >= end) return;
  for (auto root = static_cast<NodeId>(end); root-- > static_cast<NodeId>(begin);) {
    budget_caps(b, root, Atomic(b.required[root]).load(cuda::memory_order_relaxed),
                [&](NodeId id, std::uint32_t cap) { atomicMin(b.required + id, cap); });
  }
}

// With the caps settled for the current choice, keep a replacement only when
// it fits under its root's cap. Leaves above the root count at their own cap.
__global__ void decide_budget(Build b) {
  const auto root = b.graph.first_and + thread_index();
  if (!*b.selected.count || root >= b.graph.node_count) return;
  const auto* rep = replacement(b, root);
  if (!rep) return;
  std::uint32_t local[rwr::kMaxSubgraphNodes]{};
  const auto level_of = [&](Lit lit) {
    const NodeId id = lit >> 1;
    if (id >= b.graph.node_count) return local[id - b.graph.node_count];
    return id < root ? b.analysis.level[id] : b.required[id];
  };
  for (unsigned i = 0; i < rep->and_count; ++i)
    local[i] = 1 + max(level_of(rep->ands[2 * i]), level_of(rep->ands[2 * i + 1]));
  const auto decision = level_of(rep->output) <= b.required[root] ? 1u : kBudgetRejected;
  if ((decision == kBudgetRejected) != (b.dense[root] == kBudgetRejected)) b.state->signal[1] = 1;
  b.dense[root] = decision;
}

// The host walk this replaces visited roots in reverse ID order: the cap of a
// root, and so whether its replacement fits, depends only on higher IDs. For
// a fixed set of kept replacements the caps are the greatest solution of the
// cap constraints, found here the way levels are ranked. Deciding every root
// from those caps and repeating until no decision changes reaches the same
// result as the walk: by induction over descending IDs, each repeat settles
// at least the highest root that was still wrong. Returns false in settled
// when the repeat limit is reached.
Status rank_budget(Build b, bool& settled) {
  const auto ands = b.graph.node_count - b.graph.first_and;
  // The raw fanin slots are unused until the batch is materialized.
  auto* links = align_words(b.first);
  std::uint32_t signal[2];
  const auto read_signal = [&] {
    return copy_and_wait(signal, b.state->signal, sizeof(signal), cudaMemcpyDeviceToHost, nullptr);
  };
  settled = false;
  for (unsigned iteration = 0; iteration < kBudgetIterations; ++iteration) {
    reset_budget<<<blocks(ands), kBlockSize>>>(b, iteration == 0);
    std::uint32_t round = 0;
    for (;; ++round) {
      if (round == kRankRounds) return {};
      if (auto status = check(cudaMemsetAsync(links, 0, std::size_t{b.graph.node_count} *
                                                         sizeof(RankWord)), "clear budget links");
          !status) return status;
      select_budget<<<blocks(ands), kBlockSize>>>(b, links);
      if (auto status = read_signal(); !status) return status;
      if (!signal[0]) break;
      link_budget<<<blocks(b.graph.node_count), kBlockSize>>>(b, links);
      jump_budget<<<blocks(ands), kBlockSize>>>(b, links);
      sweep_budget<<<blocks(ands / kRankWindow + 2), kBlockSize>>>(
          b, (round & 1u) ? kRankWindow / 2 : 0);
    }
    decide_budget<<<blocks(ands), kBlockSize>>>(b);
    if (auto status = check(cudaGetLastError(), "rank depth budget"); !status) return status;
    if (auto status = read_signal(); !status) return status;
    if (!signal[1]) {
      settled = true;
      return {};
    }
  }
  return {};
}

// Materialize the batch with fixed slots before normalizing any literal. This
// makes even the ANDs on a long path independent during materialization.
//
// Call a replacement uphill when it names an old node at or above the old
// level of its root; reuse of an existing AND can do that. Without uphill
// replacements every edge of the batch, original or replaced, leads from an
// old node to old nodes on a strictly lower old level, with the private new
// ANDs of one replacement in between, so the batch cannot contain a cycle.
// Uphill roots are counted and marked here. They stay in the batch unless
// ranking the result finds a cycle; then the batch is rebuilt without them.
__global__ void materialize(Build b, DepthRetry retry) {
  const NodeId root = b.graph.first_and + thread_index();
  if (!*b.selected.count || root >= b.graph.node_count) return;
  const auto* rep = Rebuild{b, retry, 0}.chosen(root);
  // The level and parent slots are free on this path. They carry the old
  // levels as guesses for ranking the rebuilt graph.
  auto* level_guess = b.level;
  auto* above_guess = b.parent;
  level_guess[root] = b.analysis.level[root];
  above_guess[root] = b.analysis.rev_level[root];
  // The cycle recovery arrays are free on this path. One keeps which roots were rebuilt
  // from their own fanins, for the follow-up words.
  b.next_edge[root] = rep == nullptr;
  if (!rep) {
    b.first[root] = b.graph.fanin0[root];
    b.second[root] = b.graph.fanin1[root];
    b.live[root] = root << 1;
    return;
  }

  const NodeId base = rep->and_count ? atomicAdd(&b.state->allocated, rep->and_count)
                                      : b.graph.node_count;
  if (!fits_capacity(base, rep->and_count, b.capacity)) {
    atomicExch(&b.state->result.overflow, 1u);
    return;
  }
  bool uphill = false;
  const auto place = [&](Lit lit) {
    const auto id = lit >> 1;
    if (id >= b.graph.node_count) return ((base + id - b.graph.node_count) << 1) ^ (lit & 1u);
    uphill |= b.analysis.level[id] >= b.analysis.level[root];
    return lit;
  };
  std::uint32_t local_level[rwr::kMaxSubgraphNodes]{}, local_above[rwr::kMaxSubgraphNodes]{};
  const auto guess = [&](Lit lit) {
    const auto id = lit >> 1;
    return id < b.graph.node_count ? b.analysis.level[id] : local_level[id - b.graph.node_count];
  };
  for (unsigned i = 0; i < rep->and_count; ++i) {
    const auto node = base + i;
    b.first[node] = place(rep->ands[2 * i]);
    b.second[node] = place(rep->ands[2 * i + 1]);
    b.live[node] = node << 1;
    local_level[i] = 1 + max(guess(rep->ands[2 * i]), guess(rep->ands[2 * i + 1]));
    local_above[i] = 0;
  }
  for (unsigned i = rep->and_count; i-- > 0;) {
    level_guess[base + i] = local_level[i];
    above_guess[base + i] = b.analysis.rev_level[root] + local_above[i];
    for (const auto lit : {rep->ands[2 * i], rep->ands[2 * i + 1]}) {
      if ((lit >> 1) < b.graph.node_count) continue;
      auto& above = local_above[(lit >> 1) - b.graph.node_count];
      above = max(above, local_above[i] + 1);
    }
  }
  b.first[root] = place(rep->output);
  b.second[root] = kWaiting;
  b.live[root] = b.first[root];
  if (uphill) {
    // Only this thread reads or writes the entry of its own root.
    b.parked_at[root] = kWaiting;
    atomicAdd(&b.state->uphill, 1u);
  }
  atomicAdd(&b.state->result.committed, 1u);
  cuda::atomic_ref<std::int64_t, cuda::thread_scope_device>(b.state->result.gain)
      .fetch_add(rep->match.gain, cuda::memory_order_relaxed);
}

__global__ void drop_uphill(Build b) {
  b.state->allocated = b.graph.node_count;
  b.state->result.committed = 0;
  b.state->result.gain = 0;
  b.state->result.dropped = b.state->uphill;
  b.state->uphill = 0;
}

__device__ Lit representative(Build b, Lit lit) {
  for (unsigned i = 0; i < 64; ++i) {
    const auto id = lit >> 1;
    if (id < b.graph.first_and) return lit;
    const auto mapped = b.live[id];
    if (mapped == (id << 1)) {
      // A replacement that directly points to its own root is cyclic.
      if (b.second[id] != kWaiting) return lit;
      break;
    }
    lit = mapped ^ (lit & 1u);
  }
  atomicExch(&b.state->result.unresolved, 1u);
  return kWaiting;
}

__device__ std::size_t strash_slot(Lit a, Lit c, std::size_t mask) {
  auto key = (static_cast<unsigned long long>(a) << 32) | c;
  key ^= key >> 33;
  key *= 0xff51afd7ed558ccdULL;
  key ^= key >> 33;
  return key & mask;
}

// A node that entered the hash this pass and waits for the lowest node with its pair.
constexpr Lit kStrashLookup = kLitInvalid - 2;

__global__ void strash_parallel(Build b, Lit* first, Lit* second) {
  const NodeId node = b.graph.first_and + thread_index();
  if (node >= b.state->allocated) return;
  const auto current = b.live[node];
  Lit next = current;
  if (current != (node << 1) || b.second[node] == kWaiting) {
    next = representative(b, current);
  } else {
    const Lit x = representative(b, b.first[node]), y = representative(b, b.second[node]);
    if (x == kWaiting || y == kWaiting) return;
    const Lit a = min(x, y), c = max(x, y);
    if (a == 0 || (a ^ 1u) == c) {
      next = 0;
    } else if (a == 1 || a == c) {
      next = c;
    } else {
      first[node] = a;
      second[node] = c;
      // The lowest of the nodes with this pair keeps it, whatever order they arrive in;
      // resolve_strash reads the slot once every node is in.
      for (auto slot = strash_slot(a, c, b.hash_mask);; slot = (slot + 1) & b.hash_mask) {
        auto entry = Atomic(b.hash[slot]);
        auto owner = entry.load(cuda::memory_order_acquire);
        if (owner == 0 && entry.compare_exchange_strong(owner, node, cuda::memory_order_acq_rel))
          break;
        if (first[owner] == a && second[owner] == c) {
          entry.fetch_min(node, cuda::memory_order_acq_rel);
          break;
        }
      }
      b.dense[node] = kStrashLookup;
      return;
    }
  }
  b.dense[node] = next;
  if (next != current) atomicExch(&b.state->changed, 1u);
}

__global__ void resolve_strash(Build b, const Lit* first, const Lit* second) {
  const NodeId node = b.graph.first_and + thread_index();
  if (node >= b.state->allocated || b.dense[node] != kStrashLookup) return;
  const Lit a = first[node], c = second[node];
  for (auto slot = strash_slot(a, c, b.hash_mask);; slot = (slot + 1) & b.hash_mask) {
    const auto owner = b.hash[slot];
    if (first[owner] != a || second[owner] != c) continue;
    const Lit next = owner << 1;
    b.dense[node] = next;
    if (next != b.live[node]) atomicExch(&b.state->changed, 1u);
    return;
  }
}

__global__ void count_parallel_uses(Build b, const Lit* first, const Lit* second) {
  const NodeId node = b.graph.first_and + thread_index();
  if (node >= b.state->allocated) return;
  if (node < b.graph.node_count) b.mapping[node] = b.live[node];
  if (b.live[node] != (node << 1)) {
    b.first[node] = kLitInvalid;
    return;
  }
  b.first[node] = first[node];
  b.second[node] = second[node];
  const auto left = first[node] >> 1, right = second[node] >> 1;
  if (left >= b.graph.first_and) atomicAdd(b.pending + left, 1u);
  if (right >= b.graph.first_and) atomicAdd(b.pending + right, 1u);
}

__global__ void protect_parallel_outputs(Build b) {
  const auto i = thread_index();
  if (i >= b.graph.po_count) return;
  const auto id = output_lit(b, i) >> 1;
  if (id >= b.graph.first_and) atomicExch(b.live + id, 1u);
}

__global__ void output_depth(AigView g, const std::uint32_t* level, std::uint32_t* depth) {
  const auto i = thread_index();
  if (i < g.po_count) atomicMax(depth, level[g.pos[i] >> 1]);
}

// Mark the replacements that lengthened a path past the bound in the trial
// graph. Restoring a root's own fanins must also make that root shallower.
__global__ void mark_pruned(Build b, const std::uint32_t* level, const std::uint32_t* reverse,
                            std::uint32_t* pruned) {
  const auto root = thread_index();
  if (root >= b.graph.node_count) return;
  pruned[root] = 0;
  b.required[root] = root;
  if (root < b.graph.first_and) return;
  // Compaction left the retained flags in live and the new positions in dense.
  const auto trial = [&](NodeId old) {
    const auto id = b.mapping[old] >> 1;
    return id < b.graph.first_and ? id : b.live[id] ? b.graph.first_and + b.dense[id] : kWaiting;
  };
  const auto mapped = trial(root);
  b.required[root] = mapped;  // only read back by a commit trace
  if (mapped == kWaiting) return;
  const auto current = level[mapped];
  const auto max_path = std::uint64_t{b.bound} + 1;
  if (current + std::uint64_t{reverse[mapped]} <= max_path ||
      current + std::uint64_t{b.analysis.rev_level[root]} <= max_path) return;
  const auto level_of = [&](NodeId id) {
    if (id < b.graph.first_and) return 0u;
    const auto to = trial(id);
    return to == kWaiting ? b.analysis.level[id] : level[to];
  };
  const auto restored = 1 + max(level_of(b.graph.fanin0[root] >> 1),
                                level_of(b.graph.fanin1[root] >> 1));
  if (current > restored) pruned[root] = kBudgetRejected;
}

// Carry the guesses written by materialize over to the compact IDs.
__global__ void gather_guesses(Build b, std::uint32_t* level, std::uint32_t* above) {
  const auto i = thread_index();
  if (i < b.graph.first_and) {
    level[i] = 0;
    above[i] = b.analysis.rev_level[i];
  } else if (i < b.state->allocated && b.live[i]) {
    const auto to = b.graph.first_and + b.dense[i];
    level[to] = b.level[i];
    above[to] = b.parent[i];
  }
}

// Follow-up words under compact IDs. Compaction left the retained flags in live and the
// new positions in dense.
__global__ void mark_ranked_info(Build b, std::uint32_t* info) {
  const NodeId root = b.graph.first_and + thread_index();
  if (root >= b.graph.node_count) return;
  const auto mapped = b.mapping[root];
  const auto id = mapped >> 1;
  if (id >= b.graph.first_and && !b.live[id]) return;
  auto* word = info + (id < b.graph.first_and ? id : b.graph.first_and + b.dense[id]);
  if (b.next_edge[root] != 1) add_info(word, kInfoTarget);
  else if (!(mapped & 1u) && id >= b.graph.first_and) add_info(word, b.info_word(root));
}

__global__ void place_ranked_info(Build b, const std::uint32_t* compact, const NodeId* order,
                                  std::uint32_t nodes, std::uint32_t* info) {
  const auto i = thread_index();
  if (i < b.graph.first_and) info[i] = b.info_word(i) | (compact[i] & kInfoTarget);
  else if (i < nodes) info[order[i]] = compact[i];
}

// Root order on the parallel path: each compact AND keyed by (exact level, lowest old node
// rebuilt as it). Compaction left the retained flags in live and the new positions in dense.
__global__ void seed_root_keys(const std::uint32_t* level, NodeId first_and, std::uint32_t ands,
                               unsigned long long* key) {
  const auto i = thread_index();
  if (i < ands) key[i] = (static_cast<unsigned long long>(level[first_and + i]) << 32) | ~0u;
}

__global__ void lower_root_keys(Build b, const std::uint32_t* level, NodeId first_and,
                                unsigned long long* key) {
  const NodeId root = b.graph.first_and + thread_index();
  if (root >= b.graph.node_count) return;
  const auto id = b.mapping[root] >> 1;
  if (id < b.graph.first_and || !b.live[id]) return;
  const auto compact = b.dense[id];
  // The level half is the seeded one, so no thread reads a slot others are lowering.
  atomicMin(key + compact,
            (static_cast<unsigned long long>(level[first_and + compact]) << 32) | root);
}

__global__ void number_ands(NodeId* ids, NodeId first_and, std::uint32_t ands) {
  const auto i = thread_index();
  if (i < ands) ids[i] = first_and + i;
}

__global__ void place_ranked(const NodeId* sorted, NodeId* order, NodeId first_and,
                             std::uint32_t ands) {
  const auto i = thread_index();
  if (i < first_and) order[i] = i;
  if (i < ands) order[sorted[i]] = first_and + i;
}

// Writes the graph under its new IDs, and for the next analysis its exact
// levels and a guess of each reverse level.
__global__ void renumber_ranked(AigView from, const NodeId* sorted, const NodeId* order,
                                const std::uint32_t* level, const std::uint32_t* above,
                                Lit* first, Lit* second, Lit* pos, std::uint32_t* seed_level,
                                std::uint32_t* seed_above) {
  const auto i = thread_index();
  const auto translate = [&](Lit lit) { return (order[lit >> 1] << 1) | (lit & 1u); };
  if (i < from.first_and) {
    first[i] = 0;
    second[i] = 0;
    seed_level[i] = 0;
    seed_above[i] = above[i];
  } else if (i < from.node_count) {
    const auto old = sorted[i - from.first_and];
    const Lit a = translate(from.fanin0[old]), c = translate(from.fanin1[old]);
    first[i] = min(a, c);
    second[i] = max(a, c);
    seed_level[i] = level[old];
    seed_above[i] = above[old];
  }
  if (i < from.po_count) pos[i] = translate(pos[i]);
}

template <class T>
Status read_device(std::vector<T>& out, const void* from, std::size_t count) {
  out.resize(count);
  if (!count) return {};
  return copy_and_wait(out.data(), from, count * sizeof(T), cudaMemcpyDeviceToHost, nullptr);
}

// Returns false when the batch could not be finished here: a dependency
// cycle, or a hash that did not settle. uphill reports whether dropping the
// uphill replacements is still an option.
std::expected<bool, std::string> parallel_commit(Build b, DepthRetry retry, RankedCommit& ranked,
                                                WordBuffer& scan, WordBuffer& output,
                                                AigView& view, CommitResult& result,
                                                bool drop_uphill_winners, bool& uphill,
                                                WordBuffer* info, bool root_order) {
  const auto ands = b.graph.node_count - b.graph.first_and;
  const auto width = blocks(b.capacity - b.graph.first_and);
  auto* first = output.data();
  auto* second = first + b.capacity;
  auto* pos = second + b.capacity;
  const auto fail = [](const Status& status) { return std::unexpected(status.error()); };
  CommitTrace* trace = nullptr;
  if (ranked.trace) {
    trace = &ranked.trace->emplace_back();
    trace->retry = static_cast<unsigned>(retry);
    trace->bound = b.bound;
    trace->first_and = b.graph.first_and;
    std::uint32_t winners = 0;
    if (auto status = copy_and_wait(&winners, b.selected.count, sizeof(winners),
                                    cudaMemcpyDeviceToHost, nullptr); !status) return fail(status);
    if (auto status = read_device(trace->fanin0, b.graph.fanin0, b.graph.node_count); !status)
      return fail(status);
    if (auto status = read_device(trace->fanin1, b.graph.fanin1, b.graph.node_count); !status)
      return fail(status);
    if (auto status = read_device(trace->pos, b.graph.pos, b.graph.po_count); !status)
      return fail(status);
    if (auto status = read_device(trace->level, b.analysis.level, b.graph.node_count); !status)
      return fail(status);
    if (auto status = read_device(trace->rev_level, b.analysis.rev_level, b.graph.node_count);
        !status) return fail(status);
    if (auto status = read_device(trace->winners, b.selected.records,
                                  winners * (sizeof(ReplacementRecord) / sizeof(Lit))); !status)
      return fail(status);
    if (retry == DepthRetry::budget || retry == DepthRetry::prune) {
      if (auto status = read_device(trace->rejected, b.dense, b.graph.node_count); !status)
        return fail(status);
    }
  }
  materialize<<<blocks(ands), kBlockSize>>>(b, retry);
  if (auto status = check(cudaGetLastError(), "materialize GPU batch"); !status)
    return fail(status);
  State meta;
  const auto read_state = [&] {
    return copy_and_wait(&meta, b.state, sizeof(meta), cudaMemcpyDeviceToHost, nullptr);
  };
  if (auto status = read_state(); !status) return fail(status);
  if (meta.result.overflow) return std::unexpected("GPU commit exceeded rebuild capacity");
  if (!meta.result.winners) {
    result = meta.result;
    view = b.graph;
    if (trace) ranked.trace->pop_back();
    return true;
  }
  if (trace) {
    if (meta.allocated < b.graph.first_and || meta.allocated > b.capacity)
      return std::unexpected("GPU trace has an invalid allocated node count");
    // materialize writes AND fanins only. Keep the constant and PI slots
    // zero in the trace without reading unwritten device scratch.
    const auto read_raw = [&](std::vector<Lit>& out, const Lit* from) {
      const auto start = b.graph.first_and;
      out.resize(meta.allocated);
      return copy_and_wait(out.data() + start, from + start,
                           (meta.allocated - start) * sizeof(Lit), cudaMemcpyDeviceToHost, nullptr);
    };
    if (auto status = read_raw(trace->raw0, b.first); !status) return fail(status);
    if (auto status = read_raw(trace->raw1, b.second); !status) return fail(status);
    if (drop_uphill_winners) {
      if (auto status = read_device(trace->dropped, b.parked_at, b.graph.node_count); !status)
        return fail(status);
    }
    trace->uphill = meta.uphill;
  }
  uphill = meta.uphill && !drop_uphill_winners;
  if (meta.uphill && drop_uphill_winners) {
    drop_uphill<<<1, 1>>>(b);
    materialize<<<blocks(ands), kBlockSize>>>(b, retry);
    if (auto status = check(cudaGetLastError(), "rebuild without uphill winners"); !status)
      return fail(status);
  }

  constexpr unsigned kStrashPasses = 24;
  for (unsigned pass = 0; pass < kStrashPasses; ++pass) {
    if (auto status = check(cudaMemsetAsync(b.hash, 0, (b.hash_mask + 1) * sizeof(*b.hash)),
                            "clear parallel hash"); !status) return fail(status);
    if (auto status = check(cudaMemsetAsync(&b.state->changed, 0, sizeof(b.state->changed)),
                            "clear strash changes"); !status) return fail(status);
    strash_parallel<<<width, kBlockSize>>>(b, first, second);
    resolve_strash<<<width, kBlockSize>>>(b, first, second);
    if (auto status = check(cudaGetLastError(), "parallel strash"); !status) return fail(status);
    if (auto status = read_state(); !status) return fail(status);
    if (meta.result.unresolved) return false;
    if (!meta.changed) break;
    if (pass + 1 == kStrashPasses) return false;
    std::swap(b.live, b.dense);
  }

  count_parallel_uses<<<width, kBlockSize>>>(b, first, second);
  if (auto status = check(cudaMemsetAsync(b.live, 0, b.capacity * sizeof(*b.live)),
                          "clear parallel live flags"); !status) return fail(status);
  prepare_compact<<<1, 1>>>(b);
  if (b.graph.po_count) protect_parallel_outputs<<<blocks(b.graph.po_count), kBlockSize>>>(b);
  peel_dead<<<width, kBlockSize>>>(b);
  flag_retained<<<width, kBlockSize>>>(b);
  if (auto status = compact_graph(b, scan, output, view, result); !status) return fail(status);

  // The parallel hash imposes no ID order. Rank the compact graph for its
  // levels, then number it by level. The use counts are no longer needed.
  auto* level = b.pending;
  const std::size_t n = view.node_count;
  const auto compact_ands = view.node_count - view.first_and;
  constexpr std::size_t kSortAlign = 64;  // words; the sort gets 256-byte aligned storage
  std::size_t sort_bytes = 0;
  NodeId* none = nullptr;
  if (auto status = check(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, level, level, none,
                                                         none, compact_ands, 0, 32),
                          "size level sort"); !status) return fail(status);
  if (root_order) {
    unsigned long long* wide = nullptr;
    std::size_t wide_bytes = 0;
    if (auto status = check(cub::DeviceRadixSort::SortPairs(nullptr, wide_bytes, wide, wide, none,
                                                           none, compact_ands, 0, 64),
                            "size root order"); !status) return fail(status);
    sort_bytes = std::max(sort_bytes, wide_bytes);
  }
  // Once the graph is compact, the raw fanin slots hold the guesses under
  // compact IDs and the other per-node slots take the sort. Only the links
  // and the staged copy of the graph need the scan buffer.
  if (auto status = scan.reserve(std::max(rank_scratch_words(n, false) + 1,
                                          2 * n + kSortAlign + (sort_bytes + 3) / 4)); !status)
    return fail(status);
  auto* level_guess = b.first;
  auto* above_guess = b.second;
  bool acyclic = false;
  {
    auto* links = align_words(scan.data());
    auto* flags = reinterpret_cast<std::uint32_t*>(links + n);
    gather_guesses<<<blocks(b.capacity), kBlockSize>>>(b, level_guess, above_guess);
    RankView r{view, level, nullptr, links, nullptr, flags};
    r.level_guess = level_guess;
    std::uint32_t rounds;
    if (auto status = rank_levels(r, nullptr, rounds, acyclic); !status) return fail(status);
  }
  if (!acyclic) return false;
  if (view.po_count) output_depth<<<blocks(view.po_count), kBlockSize>>>(view, level, &b.state->result.depth);
  if (auto status = copy_and_wait(&result.depth, &b.state->result.depth, sizeof(result.depth),
                                  cudaMemcpyDeviceToHost, nullptr); !status) return fail(status);
  if (trace) {
    if (auto status = read_device(trace->trial0, view.fanin0, view.node_count); !status)
      return fail(status);
    if (auto status = read_device(trace->trial1, view.fanin1, view.node_count); !status)
      return fail(status);
    if (auto status = read_device(trace->trial_pos, view.pos, view.po_count); !status)
      return fail(status);
    if (auto status = read_device(trace->trial_level, level, view.node_count); !status)
      return fail(status);
    trace->depth = result.depth;
  }
  if (result.depth > b.bound) {
    if (retry == DepthRetry::none) {
      if (auto status = ranked.pruned.reserve(b.graph.node_count); !status) return fail(status);
      // Only the reverse levels of the trial graph are missing.
      if (auto status = scan.reserve(rank_scratch_words(n, false) + 1 + n); !status)
        return fail(status);
      auto* links = align_words(scan.data());
      auto* flags = reinterpret_cast<std::uint32_t*>(links + n);
      auto* reverse = flags + kRankFlags;
      RankView r{view, level, reverse, nullptr, links, flags};
      r.level_known = true;
      std::uint32_t rounds;
      if (auto status = rank_levels(r, nullptr, rounds, acyclic); !status) return fail(status);
      if (!acyclic) return false;
      mark_pruned<<<blocks(b.graph.node_count), kBlockSize>>>(b, level, reverse,
                                                             ranked.pruned.data());
      if (auto status = check(cudaGetLastError(), "mark pruned replacements"); !status)
        return fail(status);
      ranked.has_pruned = true;
      if (trace) {
        if (auto status = read_device(trace->pruned, ranked.pruned.data(), b.graph.node_count);
            !status) return fail(status);
        if (auto status = read_device(trace->map, b.required, b.graph.node_count); !status)
          return fail(status);
      }
    }
    if (trace) trace->finished = true;
    return true;
  }

  // The batch is kept. Mark the nodes before the per-node slots take the sort.
  // The words of the build IDs are unused on this path and hold the compact ones.
  auto* compact_info = b.info;
  if (b.info) {
    if (auto status = check(cudaMemsetAsync(compact_info, 0, n * sizeof(*compact_info)),
                            "clear follow-up words"); !status) return fail(status);
    if (ands) mark_ranked_info<<<blocks(ands), kBlockSize>>>(b, compact_info);
    if (auto status = check(cudaGetLastError(), "mark ranked follow-up words"); !status)
      return fail(status);
  }
  const auto bits = std::max(1, static_cast<int>(std::bit_width(result.depth)));
  ranked.seed_revision = 0;
  if (auto status = ranked.seed.reserve(2 * n); !status) return fail(status);
  auto* staged = scan.data();
  auto* sort_scratch = staged + 2 * n;
  sort_scratch += (kSortAlign - (reinterpret_cast<std::uintptr_t>(sort_scratch) / sizeof(Lit)) %
                                    kSortAlign) % kSortAlign;
  auto* keys = b.parent;  // spans four slots of the old node count
  auto* ids = b.live;
  auto* sorted = b.dense;
  auto* order = b.level;
  const auto bytes = n * sizeof(Lit);
  if (auto status = check(cudaMemcpyAsync(staged, view.fanin0, bytes, cudaMemcpyDeviceToDevice),
                          "stage compact graph"); !status) return fail(status);
  if (auto status = check(cudaMemcpyAsync(staged + n, view.fanin1, bytes, cudaMemcpyDeviceToDevice),
                          "stage compact graph"); !status) return fail(status);
  if (compact_ands && root_order) {
    // Compact order within a level is the strash race. Merges add no ANDs, so the four
    // old-node slots from the parent on hold both 64-bit key arrays.
    if (4 * std::uint64_t{compact_ands} + 1 > 4 * std::uint64_t{b.graph.node_count})
      return std::unexpected(std::string("GPU commit orders by root only for merges"));
    auto* wide_in = reinterpret_cast<unsigned long long*>(
        keys + (reinterpret_cast<std::uintptr_t>(keys) % 8 ? 1 : 0));
    auto* wide_out = wide_in + compact_ands;
    seed_root_keys<<<blocks(compact_ands), kBlockSize>>>(level, view.first_and, compact_ands,
                                                         wide_in);
    lower_root_keys<<<blocks(ands), kBlockSize>>>(b, level, view.first_and, wide_in);
    number_ands<<<blocks(compact_ands), kBlockSize>>>(ids, view.first_and, compact_ands);
    if (auto status = check(cudaGetLastError(), "key nodes by level and root"); !status)
      return fail(status);
    if (auto status = check(cub::DeviceRadixSort::SortPairs(sort_scratch, sort_bytes, wide_in,
                                wide_out, ids, sorted, compact_ands, 0, 32 + bits),
                            "sort nodes by level and root"); !status) return fail(status);
  } else if (compact_ands) {
    number_ands<<<blocks(compact_ands), kBlockSize>>>(ids, view.first_and, compact_ands);
    // The sort is stable, so equal levels keep their compact order.
    if (auto status = check(cub::DeviceRadixSort::SortPairs(sort_scratch, sort_bytes,
                                level + view.first_and, keys, ids, sorted, compact_ands, 0, bits),
                            "sort nodes by level"); !status) return fail(status);
  }
  place_ranked<<<blocks(std::max(view.first_and, compact_ands)), kBlockSize>>>(
      sorted, order, view.first_and, compact_ands);
  const AigView from{staged, staged + n, view.pos, view.node_count, view.first_and, view.po_count};
  renumber_ranked<<<blocks(std::max(view.node_count, view.po_count)), kBlockSize>>>(
      from, sorted, order, level, above_guess, first, second, pos, ranked.seed.data(),
      ranked.seed.data() + n);
  if (b.info) {
    place_ranked_info<<<blocks(view.node_count), kBlockSize>>>(b, compact_info, order,
                                                              view.node_count, info->data());
    result.has_info = true;
  }
  if (auto status = check(cudaGetLastError(), "renumber ranked commit"); !status) return fail(status);
  result.ranked = true;
  if (trace) {
    if (auto status = read_device(trace->final0, view.fanin0, view.node_count); !status)
      return fail(status);
    if (auto status = read_device(trace->final1, view.fanin1, view.node_count); !status)
      return fail(status);
    if (auto status = read_device(trace->final_pos, view.pos, view.po_count); !status)
      return fail(status);
    trace->finished = true;
  }
  return true;
}
