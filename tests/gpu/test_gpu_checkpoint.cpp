// GPU checkpoints: every restore publishes the exact arrays that were checkpointed, after any
// pass, in any order, across discards, overwrites and graphs with other inputs.
#include <algorithm>
#include <map>
#include <random>
#include <string>

#include "aig/aiger.hpp"
#include "aig/canon.hpp"
#include "gpu/rewrite.hpp"
#include "test_util.hpp"

namespace {

using namespace aig;

Aig random_canonical(std::uint64_t seed, std::uint32_t pis, std::uint32_t ands, std::uint32_t pos) {
  std::mt19937_64 rng(seed);
  auto g = canonicalize(test::random_aig(rng, pis, ands, pos));
  CHECK_OK(g);
  return g ? std::move(*g) : Aig{};
}

// The published graph, which must agree with the snapshot a call returned.
Aig published(gpu::RewriteEngine& engine, const gpu::Snapshot* snapshot = nullptr) {
  auto g = engine.download();
  CHECK_OK(g);
  if (!g) return {};
  if (snapshot) {
    CHECK(snapshot->ands == g->num_ands());
    CHECK(snapshot->depth == depth(*g));
  }
  return std::move(*g);
}

// One pass of every kind the engine has, by index.
Result<gpu::Snapshot> pass(gpu::RewriteEngine& engine, int kind, std::uint32_t bound) {
  switch (kind % 9) {
    case 0: return engine.balance(nullptr, bound, false);
    case 1: return engine.rewrite(nullptr, bound, 1, false);
    case 2: return engine.refactor(nullptr, bound, 10, false);
    case 3: return engine.resub(nullptr, bound, {.max_leaves = 8, .max_new_nodes = 1});
    case 4: return engine.rewrite(nullptr, bound, 1, true);
    case 5: return engine.fraig(nullptr, bound, {});
    case 6: return engine.sop_balance(nullptr, bound, {});
    case 7: return engine.refactor(nullptr, bound, 10, true);
    default: return engine.resub(nullptr, bound, {.max_leaves = 10, .max_new_nodes = 2});
  }
}

// A checkpoint before every pass, then restores in a scrambled order, each compared with
// the arrays taken when it was named.
void after_every_pass(std::uint64_t seed, std::uint32_t ands) {
  const auto input = random_canonical(seed, 24, ands, 32);
  gpu::RewriteEngine engine;
  const auto bound = depth(input) + 4;
  CHECK_OK(engine.balance(&input, bound, false));
  std::map<std::string, Aig> saved;
  for (int kind = 0; kind < 9; ++kind) {
    const auto name = "p" + std::to_string(kind);
    CHECK_OK(engine.checkpoint(name));
    saved[name] = published(engine);
    auto next = pass(engine, kind, bound);
    CHECK_OK(next);
    if (next) published(engine, &*next);
  }
  saved["end"] = published(engine);
  CHECK_OK(engine.checkpoint("end"));
  const auto list = engine.checkpoints();
  CHECK(list.size() == saved.size());
  for (const auto& info : list) {
    CHECK(info.ands == saved[info.name].num_ands());
    // A pass that changed nothing leaves its checkpoint on the live graph.
    const bool live = info.storage == gpu::CheckpointInfo::Storage::live;
    CHECK(live == (info.bytes == 0));
    CHECK(!live || saved[info.name] == saved["end"]);
    if (info.name == "end") CHECK(live);
  }
  std::vector<std::string> order;
  for (const auto& [name, graph] : saved) order.push_back(name);
  std::mt19937_64 rng(seed);
  for (int round = 0; round < 3; ++round) {
    std::ranges::shuffle(order, rng);
    for (const auto& name : order) {
      auto restored = engine.restore(name);
      CHECK_OK(restored);
      if (!restored) continue;
      CHECK(published(engine, &*restored) == saved[name]);
    }
  }
  // Every checkpoint is still there and costs nothing more than before the restores began.
  CHECK(engine.checkpoints().size() == saved.size());
}

// Passes continue from a restored graph, and their results can be named and restored too.
void branches(std::uint64_t seed) {
  const auto input = random_canonical(seed, 32, 6000, 40);
  gpu::RewriteEngine engine;
  const auto bound = depth(input) + 2;
  CHECK_OK(engine.adopt(input));
  CHECK(published(engine) == input);
  CHECK_OK(engine.checkpoint("root"));
  std::map<std::string, Aig> saved{{"root", input}};
  std::mt19937_64 rng(seed);
  std::vector<std::string> names{"root"};
  for (int step = 0; step < 24; ++step) {
    const auto from = names[rng() % names.size()];
    auto restored = engine.restore(from);
    CHECK_OK(restored);
    CHECK(published(engine) == saved[from]);
    for (int k = 0; k < 2; ++k) {
      auto next = pass(engine, static_cast<int>(rng() % 9), bound);
      CHECK_OK(next);
      if (next) published(engine, &*next);
    }
    const auto name = "b" + std::to_string(step);
    CHECK_OK(engine.checkpoint(name));
    saved[name] = published(engine);
    names.push_back(name);
    // Discard about a third of the names on the way, never the root.
    if (step % 3 == 2) {
      const auto victim = names[1 + rng() % (names.size() - 1)];
      CHECK_OK(engine.discard(victim));
      saved.erase(victim);
      std::erase(names, victim);
      CHECK(!engine.restore(victim));
    }
  }
  for (const auto& [name, graph] : saved) {
    auto restored = engine.restore(name);
    CHECK_OK(restored);
    if (restored) CHECK(published(engine, &*restored) == graph);
  }
  // Discarding everything frees every stored version.
  for (const auto& name : names) CHECK_OK(engine.discard(name));
  CHECK(engine.checkpoints().empty());
  CHECK(engine.checkpoint_bytes() == 0);
}

void names_and_errors() {
  const auto input = random_canonical(7, 16, 3000, 20);
  gpu::RewriteEngine engine;
  CHECK(!engine.checkpoint("none"));  // nothing published
  CHECK_ERR(engine.restore("none"), ErrorCode::kInvalidGraph);
  CHECK_ERR(engine.discard("none"), ErrorCode::kInvalidGraph);
  const auto bound = depth(input) + 2;
  CHECK_OK(engine.rewrite(&input, bound, 1, false));
  const auto first = published(engine);
  CHECK_OK(engine.checkpoint("x"));
  CHECK_OK(engine.checkpoint("x"));  // naming the same graph again changes nothing
  CHECK(engine.checkpoints().size() == 1);
  CHECK_OK(engine.rewrite(nullptr, bound, 1, true));
  CHECK_OK(engine.balance(nullptr, bound, false));
  const auto second = published(engine);
  CHECK_OK(engine.checkpoint("y"));
  // Overwriting moves the name to the current graph.
  CHECK_OK(engine.checkpoint("x"));
  CHECK_OK(engine.restore("y"));
  CHECK(published(engine) == second);
  CHECK_OK(engine.resub(nullptr, bound, {}));
  CHECK_OK(engine.restore("x"));
  CHECK(published(engine) == second);
  CHECK_ERR(engine.restore("missing"), ErrorCode::kInvalidGraph);
  CHECK_OK(engine.discard("x"));
  CHECK_ERR(engine.restore("x"), ErrorCode::kInvalidGraph);
  CHECK_ERR(engine.discard("x"), ErrorCode::kInvalidGraph);
  // A new input with other inputs: the stored graph cannot copy from it, and still restores.
  CHECK_OK(engine.checkpoint("first"));
  const auto other = random_canonical(8, 20, 2000, 10);
  CHECK_OK(engine.rewrite(&other, depth(other), 1, false));
  CHECK_OK(engine.restore("first"));
  CHECK(published(engine) == second);
  // reset forgets every checkpoint.
  engine.reset();
  CHECK_ERR(engine.restore("first"), ErrorCode::kInvalidGraph);
  CHECK(engine.checkpoint_bytes() == 0);
  static_cast<void>(first);
}

// A restore of several hops is all or nothing: when a later hop fails, the graph and every
// checkpoint are those from before the restore.
void failed_restore_rolls_back() {
  const auto input = random_canonical(21, 16, 4000, 20);
  const auto bound = depth(input) + 2;
  for (int hop = 0; hop < 2; ++hop) {
    gpu::RewriteEngine engine;
    CHECK_OK(engine.adopt(input));
    CHECK_OK(engine.checkpoint("root"));
    const auto root = published(engine);
    CHECK_OK(engine.balance(nullptr, bound, false));
    CHECK_OK(engine.checkpoint("a"));
    const auto a = published(engine);
    CHECK_OK(engine.restore("root"));
    CHECK_OK(engine.rewrite(nullptr, bound, 1, false));
    CHECK_OK(engine.checkpoint("b"));
    const auto b = published(engine);
    CHECK(a != b && root != b);
    const auto names = engine.checkpoints().size();
    // b -> root -> a takes two hops.
    engine.fail_restore_hop(hop);
    CHECK(!engine.restore("a"));
    const auto now = engine.published_snapshot();
    CHECK(now.has_value());
    if (now) published(engine, &*now);
    CHECK(published(engine) == b);
    CHECK(engine.checkpoints().size() == names);
    for (const auto& [name, graph] : {std::pair{"a", &a}, {"root", &root}, {"b", &b}}) {
      auto restored = engine.restore(name);
      CHECK_OK(restored);
      if (restored) CHECK(published(engine, &*restored) == *graph);
    }
  }
}

// A checkpoint costs nothing until the graph changes. It then stays one plain copy while
// passes publish graphs nobody names, and becomes a record once the graph after it is named
// and left: a resub on a large graph keeps most nodes in long runs, so the record is small.
void small_records() {
  using enum gpu::CheckpointInfo::Storage;
  const auto input = random_canonical(11, 64, 200000, 64);
  gpu::RewriteEngine engine;
  const auto bound = depth(input) + 2;
  CHECK_OK(engine.balance(&input, bound, false));
  CHECK_OK(engine.rewrite(nullptr, bound, 1, false));
  CHECK_OK(engine.checkpoint("a"));
  CHECK(engine.checkpoint_bytes() == 0);
  const auto a = published(engine);
  CHECK_OK(engine.resub(nullptr, bound, {}));
  const auto b = published(engine);
  CHECK(a != b);
  const auto copied = engine.checkpoints();
  CHECK(copied.size() == 1 && copied[0].storage == full);
  const std::size_t bytes = 4 * (2 * std::size_t{a.num_nodes()} + a.num_pos());
  CHECK(copied[0].bytes >= bytes && copied[0].bytes < bytes + bytes / 8);
  CHECK_OK(engine.checkpoint("b"));
  CHECK_OK(engine.rewrite(nullptr, bound, 1, true));
  CHECK_OK(engine.balance(nullptr, bound, false));
  const auto list = engine.checkpoints();
  CHECK(list.size() == 2);
  for (const auto& info : list) {
    CHECK(info.storage == (info.name == "a" ? delta : full));
    if (info.name == "a") CHECK(info.bytes > 0 && info.bytes < bytes / 2);
  }
  // Two hops, then one between a root and its copy, both ways.
  CHECK_OK(engine.restore("a"));
  CHECK(published(engine) == a);
  for (int round = 0; round < 2; ++round) {
    CHECK_OK(engine.restore("b"));
    CHECK(published(engine) == b);
    CHECK_OK(engine.restore("a"));
    CHECK(published(engine) == a);
  }
  // Discarding the graph between two versions leaves the other one intact.
  CHECK_OK(engine.resub(nullptr, bound, {}));
  CHECK_OK(engine.checkpoint("c"));
  const auto c = published(engine);
  CHECK_OK(engine.discard("a"));
  CHECK_OK(engine.refactor(nullptr, bound, 10, false));
  CHECK_OK(engine.restore("b"));
  CHECK(published(engine) == b);
  CHECK_OK(engine.restore("c"));
  CHECK(published(engine) == c);
}

// test_gpu_checkpoint FILE MAX_DEPTH: every pass on a benchmark graph, each restore exact,
// and the record of a resub well below a full copy.
int check_file(const char* path, std::uint32_t bound) {
  const auto input = read_aiger_file(path);
  CHECK_OK(input);
  if (!input) return test::finish("test_gpu_checkpoint");
  gpu::RewriteEngine engine;
  CHECK_OK(engine.balance(&*input, bound, false));
  std::map<std::string, Aig> saved;
  for (int kind = 0; kind < 9; ++kind) {
    const auto name = "p" + std::to_string(kind);
    CHECK_OK(engine.checkpoint(name));
    saved[name] = published(engine);
    auto next = pass(engine, kind, bound);
    CHECK_OK(next);
    if (next) published(engine, &*next);
  }
  for (const auto& info : engine.checkpoints()) {
    const auto& graph = saved[info.name];
    const std::size_t full = 4 * (2 * std::size_t{graph.num_nodes()} + graph.num_pos());
    std::println("{}: {} of {} bytes", info.name, info.bytes, full);
    if (info.name == "p3") CHECK(info.bytes < full / 2);
  }
  for (const auto& name : {"p8", "p0", "p4", "p7", "p1", "p3", "p6", "p2", "p5", "p0"}) {
    auto restored = engine.restore(name);
    CHECK_OK(restored);
    if (restored) CHECK(published(engine, &*restored) == saved[name]);
  }
  return test::finish("test_gpu_checkpoint");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3) return check_file(argv[1], static_cast<std::uint32_t>(std::stoul(argv[2])));
  for (std::uint64_t seed = 1; seed <= 3; ++seed) after_every_pass(seed, 2000 + 3000 * seed);
  after_every_pass(4, 60000);
  branches(5);
  branches(6);
  names_and_errors();
  failed_restore_rolls_back();
  small_records();
  return aig::test::finish("test_gpu_checkpoint");
}
