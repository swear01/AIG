// Device normalization of a read graph (RewriteEngine::load): the published graph is the
// host reference canonicalize() of the same parse, node for node, with its depth; an
// input the device rejects leaves the graph and the checkpoints before it.
#include <filesystem>
#include <random>
#include <string>

#include "aig/aiger.hpp"
#include "aig/canon.hpp"
#include "gpu/rewrite.hpp"
#include "test_util.hpp"

namespace {

using namespace aig;

void same_as_host(gpu::RewriteEngine& engine, const Aig& raw, const std::string& what) {
  const auto reference = canonicalize(raw);
  CHECK_OK(reference);
  const auto loaded = engine.load(raw);
  CHECK_OK(loaded);
  if (!reference || !loaded) return;
  const auto device = engine.download();
  CHECK_OK(device);
  if (!device) return;
  if (!(*device == *reference)) std::println(stderr, "{}: differs from the host form", what);
  CHECK(*device == *reference);
  CHECK(loaded->ands == reference->num_ands());
  CHECK(loaded->depth == depth(*reference));
}

// Duplicates, dangling ANDs, every trivial case, outputs on constants, inputs and
// complements, and a merge that only shows once its fanins merged.
Aig crafted() {
  Aig g = Aig::with_inputs(3);
  const Lit a = make_lit(1), b = make_lit(2), c = make_lit(3);
  const Lit ab = g.add_and(a, b);
  const Lit ba = g.add_and(b, a);                      // duplicate, swapped
  g.add_and(a, lit_not(a));                            // x & !x = 0
  const Lit aa = g.add_and(a, a);                      // x & x = x
  const Lit t = g.add_and(kLitTrue, c);                // 1 & x = x
  const Lit z = g.add_and(kLitFalse, b);               // 0 & x = 0
  const Lit abc1 = g.add_and(ab, c);
  const Lit abc2 = g.add_and(c, ba);                   // equal once ba merged into ab
  g.add_and(lit_not(abc1), aa);                        // dangling
  const Lit top = g.add_and(abc2, lit_not(t));
  g.add_po(top);
  g.add_po(lit_not(abc1));
  g.add_po(z);
  g.add_po(kLitTrue);
  g.add_po(lit_not(b));
  g.add_po(aa);
  return g;
}

void small_graphs() {
  gpu::RewriteEngine engine;
  same_as_host(engine, crafted(), "crafted");
  same_as_host(engine, Aig::with_inputs(0), "empty");
  for (std::uint64_t seed = 1; seed <= 40; ++seed) {
    std::mt19937_64 rng(seed);
    const auto pis = 1 + static_cast<std::uint32_t>(rng() % 40);
    const auto ands = static_cast<std::uint32_t>(rng() % (seed < 30 ? 300 : 40000));
    const auto pos = 1 + static_cast<std::uint32_t>(rng() % 50);
    same_as_host(engine, test::random_aig(rng, pis, ands, pos), "seed " + std::to_string(seed));
  }
  for (const auto& entry : std::filesystem::directory_iterator(AIG_FIXTURE_DIR)) {
    const auto& path = entry.path();
    if (path.extension() != ".aig" && path.extension() != ".aag") continue;
    auto raw = parse_aiger_file(path);
    if (!raw) continue;  // fixtures of parse errors
    same_as_host(engine, *raw, path.filename().string());
  }
}

// A rejected input keeps the published graph and its checkpoints.
void rejected_input() {
  gpu::RewriteEngine engine;
  std::mt19937_64 rng(7);
  const auto first = test::random_aig(rng, 8, 200, 6);
  CHECK_OK(engine.load(first));
  const auto before = engine.download();
  CHECK_OK(before);
  CHECK_OK(engine.checkpoint("kept"));
  Aig cyclic = Aig::with_inputs(2);
  cyclic.add_and(make_lit(1), make_lit(2));
  cyclic.fanin1.back() = make_lit(3);  // reads itself
  cyclic.add_po(make_lit(3));
  CHECK(!engine.load(cyclic));
  const auto after = engine.download();
  CHECK_OK(after);
  if (before && after) CHECK(*before == *after);
  CHECK(engine.checkpoints().size() == 1);
  CHECK_OK(engine.restore("kept"));
  // A graph that loads drops them.
  CHECK_OK(engine.load(first));
  CHECK(engine.checkpoints().empty());
}

int check_file(const char* path) {
  auto raw = parse_aiger_file(path);
  CHECK_OK(raw);
  if (!raw) return aig::test::finish("test_gpu_normalize");
  gpu::RewriteEngine engine;
  same_as_host(engine, *raw, path);
  return aig::test::finish("test_gpu_normalize");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2) return check_file(argv[1]);
  small_graphs();
  rejected_input();
  return aig::test::finish("test_gpu_normalize");
}
