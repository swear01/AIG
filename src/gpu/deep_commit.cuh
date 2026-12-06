// Narrow deep-graph commit, included beside the shared CUDA commit helpers.

// Reverse old-ID order gives the same cap dependencies as the device walk.
// Reuse the graph and timing already read back by narrow analysis.
Status assign_host_budget(Build b, HostCommit& host, const Aig& graph, const Analysis& timing) {
  std::uint32_t count = 0;
  if (auto status = check(cudaMemcpy(&count, b.selected.count, sizeof(count), cudaMemcpyDeviceToHost),
                          "read depth budget winner count"); !status) return status;
  const auto bytes = std::size_t{count} * sizeof(ReplacementRecord);
  host.winner_words.resize(bytes / sizeof(Lit));
  if (auto status = check(cudaMemcpy(host.winner_words.data(), b.selected.records, bytes,
                                      cudaMemcpyDeviceToHost),
                          "read depth budget winners"); !status) return status;
  constexpr auto words = sizeof(ReplacementRecord) / sizeof(Lit);
  host.order.assign(b.graph.node_count, 0);
  host.rejected.assign(b.graph.node_count, 0);
  host.required.resize(b.graph.node_count);
  static_assert(offsetof(ReplacementRecord, match) == 0 && offsetof(Match, root) == 0);
  for (std::uint32_t i = 0; i < count; ++i) host.order[host.winner_words[i * words]] = i + 1;
  for (NodeId id = 0; id < b.graph.node_count; ++id) {
    const auto dist = timing.rev_level[id] - 1;
    const auto cap = b.bound >= dist ? std::min(b.bound - dist, b.capacity) : 0;
    host.required[id] = std::max(timing.level[id], cap);
  }
  for (NodeId root = b.graph.node_count; root-- > b.graph.first_and;) {
    const auto limit = host.required[root];
    const auto constrain = [&](NodeId id, std::uint32_t cap) {
      if (id >= b.graph.first_and && id < root)
        host.required[id] = std::min(host.required[id], cap);
    };
    const auto fanin_limit = limit ? limit - 1 : 0;
    constrain(lit_id(graph.fanin0[root]), fanin_limit);
    constrain(lit_id(graph.fanin1[root]), fanin_limit);
    const auto index = host.order[root];
    if (!index) continue;
    ReplacementRecord rep;
    std::memcpy(&rep, host.winner_words.data() + (index - 1) * words, sizeof(rep));
    std::uint32_t local[rwr::kMaxSubgraphNodes]{};
    const auto level_of = [&](Lit lit) {
      const NodeId id = lit_id(lit);
      if (id >= b.graph.node_count) return local[id - b.graph.node_count];
      return id < root ? timing.level[id] : host.required[id];
    };
    for (unsigned i = 0; i < rep.and_count; ++i)
      local[i] = 1 + std::max(level_of(rep.ands[2 * i]), level_of(rep.ands[2 * i + 1]));
    if (level_of(rep.output) > limit) {
      host.rejected[root] = kBudgetRejected;
      continue;
    }
    std::fill_n(local, rep.and_count, kWaiting);
    const auto require = [&](Lit lit, std::uint32_t cap) {
      const NodeId id = lit_id(lit);
      if (id < b.graph.node_count) {
        constrain(id, cap);
      } else {
        auto& need = local[id - b.graph.node_count];
        need = std::min(need, cap);
      }
    };
    require(rep.output, limit);
    for (unsigned i = rep.and_count; i-- > 0;) {
      if (local[i] == kWaiting) continue;
      const auto cap = local[i] ? local[i] - 1 : 0;
      require(rep.ands[2 * i], cap);
      require(rep.ands[2 * i + 1], cap);
    }
  }
  return {};
}

// Materialize the batch with fixed slots before normalizing any literal. This
// makes even the ANDs on a long path independent during materialization.
__global__ void materialize(Build b, DepthRetry retry) {
  const NodeId root = b.graph.first_and + thread_index();
  if (!*b.selected.count || root >= b.graph.node_count) return;
  const auto* rep = Rebuild{b, retry, 0}.chosen(root);
  if (!rep) {
    b.first[root] = b.graph.fanin0[root];
    b.second[root] = b.graph.fanin1[root];
    b.live[root] = root << 1;
    return;
  }

  const NodeId base = rep->and_count ? atomicAdd(&b.state->allocated, rep->and_count)
                                      : b.graph.node_count;
  if (base + rep->and_count > b.capacity) {
    atomicExch(&b.state->result.overflow, 1u);
    return;
  }
  const auto place = [&](Lit lit) {
    const auto id = lit >> 1;
    if (id >= b.graph.node_count) return ((base + id - b.graph.node_count) << 1) ^ (lit & 1u);
    if (id >= root) atomicExch(&b.state->forward, 1u);
    return lit;
  };
  for (unsigned i = 0; i < rep->and_count; ++i) {
    const auto node = base + i;
    b.first[node] = place(rep->ands[2 * i]);
    b.second[node] = place(rep->ands[2 * i + 1]);
    b.live[node] = node << 1;
  }
  b.first[root] = place(rep->output);
  b.second[root] = kWaiting;
  b.live[root] = b.first[root];
  atomicAdd(&b.state->result.committed, 1u);
  cuda::atomic_ref<std::int64_t, cuda::thread_scope_device>(b.state->result.gain)
      .fetch_add(rep->match.gain, cuda::memory_order_relaxed);
}

__global__ void drop_parallel_cycles(Build b, std::uint32_t count) {
  const auto i = thread_index();
  if (i < count) b.parked_at[b.required[i]] = kWaiting;
  if (i == 0) {
    b.state->allocated = b.graph.node_count;
    b.state->result.committed = 0;
    b.state->result.gain = 0;
    b.state->result.dropped = count;
  }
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
      auto key = (static_cast<unsigned long long>(a) << 32) | c;
      key ^= key >> 33;
      key *= 0xff51afd7ed558ccdULL;
      key ^= key >> 33;
      for (auto slot = key & b.hash_mask;; slot = (slot + 1) & b.hash_mask) {
        auto entry = Atomic(b.hash[slot]);
        auto owner = entry.load(cuda::memory_order_acquire);
        if (owner == 0 && entry.compare_exchange_strong(owner, node, cuda::memory_order_acq_rel))
          break;
        if (first[owner] == a && second[owner] == c) {
          next = owner << 1;
          break;
        }
      }
    }
  }
  b.dense[node] = next;
  if (next != current) atomicExch(&b.state->changed, 1u);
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


// The parallel hash does not impose an ID order. On narrow, deep graphs a
// linear host walk labels the compact graph much faster than a device queue.
std::expected<bool, std::string> order_parallel(AigView g, HostCommit& host,
                                               std::uint32_t& depth, bool aliases = false) {
  host.first.resize(g.node_count);
  host.second.resize(g.node_count);
  host.pos.resize(g.po_count);
  host.order.assign(g.node_count, kWaiting);
  if (!aliases) host.level.resize(g.node_count);
  host.stack.clear();
  host.topological.clear();
  // Entries below first_and are inputs, which the device never writes. Keep
  // them zero and copy only the AND tail.
  const auto read = [](std::vector<Lit>& dest, const Lit* src, NodeId skip) -> Status {
    std::fill_n(dest.begin(), std::min<std::size_t>(skip, dest.size()), Lit{0});
    if (dest.size() <= skip) return {};
    return check(cudaMemcpy(dest.data() + skip, src + skip, (dest.size() - skip) * sizeof(Lit),
                            cudaMemcpyDeviceToHost), "read parallel commit graph");
  };
  if (auto status = read(host.first, g.fanin0, g.first_and); !status)
    return std::unexpected(status.error());
  if (auto status = read(host.second, g.fanin1, g.first_and); !status)
    return std::unexpected(status.error());
  if (auto status = read(host.pos, g.pos, 0); !status) return std::unexpected(status.error());
  for (NodeId i = 0; i < g.first_and; ++i) host.order[i] = i;
  if (!aliases) std::fill_n(host.level.begin(), g.first_and, 0);
  NodeId next = g.first_and;
  const auto right = [&](NodeId node) {
    return aliases && host.second[node] == kWaiting ? 0 : lit_id(host.second[node]);
  };
  const auto finish = [&](NodeId node, NodeId a, NodeId c) {
    host.order[node] = next++;
    if (!aliases) {
      host.topological.push_back(node);
      host.level[node] = 1 + std::max(host.level[a], host.level[c]);
    }
  };
  for (NodeId i = g.first_and; i < g.node_count; ++i) {
    if (host.order[i] != kWaiting) continue;
    const auto a = lit_id(host.first[i]), c = right(i);
    if (a >= g.node_count || c >= g.node_count) return false;
    if (host.order[a] < kParked && host.order[c] < kParked) {
      finish(i, a, c);
      continue;
    }
    host.order[i] = kParked;
    host.stack.push_back(i);
    while (!host.stack.empty()) {
      const auto node = host.stack.back();
      const auto a = lit_id(host.first[node]);
      const auto c = right(node);
      if (a >= g.node_count || c >= g.node_count) return false;
      const auto child = host.order[a] >= kParked ? a : c;
      if (host.order[child] == kParked) {
        if (!aliases || !host.graph) return false;
        auto hit = host.stack.rbegin();
        for (;; ++hit) {
          if (*hit < host.graph->num_nodes() && host.second[*hit] == kWaiting) break;
          if (*hit == child) return false;
        }
        const auto root = *hit;
        host.dropped.push_back(root);
        host.first[root] = host.graph->fanin0[root];
        host.second[root] = host.graph->fanin1[root];
        while (host.stack.back() != root) {
          host.order[host.stack.back()] = kWaiting;
          host.stack.pop_back();
        }
        continue;
      }
      if (host.order[child] == kWaiting) {
        host.order[child] = kParked;
        host.stack.push_back(child);
        continue;
      }
      finish(node, a, c);
      host.stack.pop_back();
    }
  }
  depth = 0;
  for (const auto lit : host.pos) {
    if (lit_id(lit) >= g.node_count) return false;
    depth = std::max(depth, host.level[lit_id(lit)]);
  }
  return true;
}

__global__ void map_parallel_timing(Build b) {
  const auto node = b.graph.first_and + thread_index();
  if (node >= b.graph.node_count) return;
  const auto mapped = b.mapping[node];
  const auto id = mapped >> 1;
  b.level[node] = id < b.graph.first_and ? id :
      b.live[id] ? b.graph.first_and + b.dense[id] : kWaiting;
}

Status prune_parallel(Build b, AigView trial, HostCommit& host) {
  host.map.resize(b.graph.node_count);
  host.reverse.assign(trial.node_count, 0);
  host.pruned.assign(b.graph.node_count, 0);
  map_parallel_timing<<<blocks(b.graph.node_count - b.graph.first_and), kBlockSize>>>(b);
  if (auto status = copy_and_wait(host.map.data(), b.level,
                                  host.map.size() * sizeof(NodeId), cudaMemcpyDeviceToHost, nullptr);
      !status) return status;
  for (const auto lit : host.pos) host.reverse[lit_id(lit)] = 1;
  for (auto it = host.topological.rbegin(); it != host.topological.rend(); ++it) {
    const auto node = *it;
    const auto a = lit_id(host.first[node]), c = lit_id(host.second[node]);
    const auto next = host.reverse[node] + 1;
    host.reverse[a] = std::max(host.reverse[a], next);
    host.reverse[c] = std::max(host.reverse[c], next);
  }
  const auto level = [&](NodeId id) {
    if (id < b.graph.first_and) return 0u;
    return host.map[id] == kWaiting ? host.timing->level[id] : host.level[host.map[id]];
  };
  const auto max_path = std::uint64_t{b.bound} + 1;
  for (NodeId root = b.graph.first_and; root < b.graph.node_count; ++root) {
    const auto mapped = host.map[root];
    if (mapped == kWaiting) continue;
    const auto current = host.level[mapped];
    if (current + std::uint64_t{host.reverse[mapped]} <= max_path ||
        current + std::uint64_t{host.timing->rev_level[root]} <= max_path) continue;
    const auto restored = 1 + std::max(level(lit_id(host.graph->fanin0[root])),
                                       level(lit_id(host.graph->fanin1[root])));
    if (current > restored) host.pruned[root] = kBudgetRejected;
  }
  return {};

}

Status publish_parallel(AigView view, HostCommit& host, Lit* first, Lit* second, Lit* pos) {
  auto& graph = host.ordered;
  graph.num_pis = view.first_and - 1;
  graph.fanin0.resize(view.node_count);
  graph.fanin1.resize(view.node_count);
  graph.pos.resize(view.po_count);
  const auto translate = [&](Lit lit) {
    return make_lit(host.order[lit_id(lit)], lit_is_complement(lit));
  };
  for (const auto node : host.topological) {
    const auto id = host.order[node];
    const auto a = translate(host.first[node]), c = translate(host.second[node]);
    graph.fanin0[id] = std::min(a, c);
    graph.fanin1[id] = std::max(a, c);
  }
  std::fill_n(graph.fanin0.begin(), view.first_and, 0);
  std::fill_n(graph.fanin1.begin(), view.first_and, 0);
  std::ranges::transform(host.pos, graph.pos.begin(), translate);
  const auto copy = [](Lit* dst, const std::vector<Lit>& src) {
    if (src.empty()) return Status{};
    return check(cudaMemcpy(dst, src.data(), src.size() * sizeof(Lit), cudaMemcpyHostToDevice),
                 "upload ordered commit graph");
  };
  if (auto status = copy(first, graph.fanin0); !status) return status;
  if (auto status = copy(second, graph.fanin1); !status) return status;
  if (auto status = copy(pos, graph.pos); !status) return status;
  host.has_ordered = true;
  return {};
}

std::expected<bool, std::string> parallel_commit(Build b, DepthRetry retry, HostCommit& host,
                                                WordBuffer& scan, WordBuffer& output,
                                                AigView& view, CommitResult& result,
                                                bool track_changes) {
  const auto ands = b.graph.node_count - b.graph.first_and;
  const auto width = blocks(b.capacity - b.graph.first_and);
  auto* first = output.data();
  auto* second = first + b.capacity;
  auto* pos = second + b.capacity;
  materialize<<<blocks(ands), kBlockSize>>>(b, retry);
  if (auto status = check(cudaGetLastError(), "materialize GPU batch"); !status)
    return std::unexpected(status.error());
  State meta;
  const auto read_state = [&] {
    return copy_and_wait(&meta, b.state, sizeof(meta), cudaMemcpyDeviceToHost, nullptr);
  };
  if (auto status = read_state(); !status) return std::unexpected(status.error());
  if (meta.result.overflow) return std::unexpected("GPU commit exceeded rebuild capacity");
  if (!meta.result.winners) {
    result = meta.result;
    view = b.graph;
    return true;
  }
  if (meta.forward) {
    // Old IDs already order the original edges. Check batches with forward
    // references before simplification can hide a replacement cycle.
    const AigView raw{b.first, b.second, nullptr, meta.allocated, b.graph.first_and, 0};
    std::uint32_t unused;
    host.dropped.clear();
    const auto ordered = order_parallel(raw, host, unused, true);
    if (!ordered || !*ordered) return ordered;
    if (!host.dropped.empty()) {
      const auto count = static_cast<std::uint32_t>(host.dropped.size());
      if (auto status = check(cudaMemcpy(b.required, host.dropped.data(),
                                        host.dropped.size() * sizeof(NodeId),
                                        cudaMemcpyHostToDevice), "upload cyclic winner drops"); !status)
        return std::unexpected(status.error());
      drop_parallel_cycles<<<blocks(count), kBlockSize>>>(b, count);
      materialize<<<blocks(ands), kBlockSize>>>(b, retry);
      if (auto status = check(cudaGetLastError(), "rebuild without cyclic winners"); !status)
        return std::unexpected(status.error());
    }
  }

  constexpr unsigned kStrashPasses = 24;
  for (unsigned pass = 0; pass < kStrashPasses; ++pass) {
    if (auto status = check(cudaMemsetAsync(b.hash, 0, (b.hash_mask + 1) * sizeof(*b.hash)),
                            "clear parallel hash"); !status) return std::unexpected(status.error());
    if (auto status = check(cudaMemsetAsync(&b.state->changed, 0, sizeof(b.state->changed)),
                            "clear strash changes"); !status) return std::unexpected(status.error());
    strash_parallel<<<width, kBlockSize>>>(b, first, second);
    if (auto status = check(cudaGetLastError(), "parallel strash"); !status)
      return std::unexpected(status.error());
    if (auto status = read_state(); !status) return std::unexpected(status.error());
    if (meta.result.unresolved) return false;
    if (!meta.changed) break;
    if (pass + 1 == kStrashPasses) return false;
    std::swap(b.live, b.dense);
  }

  count_parallel_uses<<<width, kBlockSize>>>(b, first, second);
  if (auto status = check(cudaMemsetAsync(b.live, 0, b.capacity * sizeof(*b.live)),
                          "clear parallel live flags"); !status) return std::unexpected(status.error());
  prepare_compact<<<1, 1>>>(b);
  if (b.graph.po_count) protect_parallel_outputs<<<blocks(b.graph.po_count), kBlockSize>>>(b);
  peel_dead<<<width, kBlockSize>>>(b);
  flag_retained<<<width, kBlockSize>>>(b);
  if (auto status = compact_graph(b, scan, output, view, result, track_changes); !status)
    return std::unexpected(status.error());

  const auto ordered = order_parallel(view, host, result.depth);
  if (!ordered || !*ordered) return ordered;
  if (result.depth > b.bound) {
    constexpr auto kPruneMaxAnds = 65536u;
    if (retry == DepthRetry::none && ands < kPruneMaxAnds && host.graph && host.timing) {
      if (auto status = prune_parallel(b, view, host); !status)
        return std::unexpected(status.error());
    }
    return true;
  }
  if (auto status = publish_parallel(view, host, first, second, pos); !status)
    return std::unexpected(status.error());
  if (track_changes && result.committed) {
    auto& mapping = host.old_to_new;
    mapping.resize(b.graph.node_count);
    const auto first_and = b.graph.first_and;
    // Compaction saved phase and liveness in the scratch levels; apply the
    // additional host topological renumbering before exposing these literals.
    if (auto status = copy_and_wait(mapping.data() + first_and, b.level + first_and,
                                    std::size_t{ands} * sizeof(Lit),
                                    cudaMemcpyDeviceToHost, nullptr); !status) {
      mapping.clear();
      return std::unexpected(status.error());
    }
    for (NodeId id = 0; id < first_and; ++id) mapping[id] = make_lit(id);
    for (NodeId id = first_and; id < b.graph.node_count; ++id) {
      auto& lit = mapping[id];
      if (lit != kLitInvalid) lit = make_lit(host.order[lit_id(lit)], lit_is_complement(lit));
    }
  }
  return true;
}
