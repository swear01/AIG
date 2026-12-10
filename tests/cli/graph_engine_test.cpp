// GraphEngine: read/stats/write/run, --max-depth resolution, error paths,
// and a CEC round trip of the written file against the input.
#include <cstdio>
#include <filesystem>
#include <functional>
#include <optional>
#include <print>
#include <string>
#include <vector>

#include "aig/aiger.hpp"
#ifdef AIG_GRAPH_ENGINE_CEC
#include "cec.hpp"
#endif
#include "engine.hpp"

namespace {

int failures = 0;

#define EXPECT(cond, what)                                      \
  do {                                                          \
    if (!(cond)) {                                              \
      std::println(stderr, "FAIL {}:{}: {}", __LINE__, what, #cond); \
      ++failures;                                               \
    }                                                           \
  } while (0)

const std::filesystem::path kDir = AIG_FIXTURE_DIR;

}  // namespace

int main() {
  using namespace aig;
  using namespace aig::cli;
#ifdef AIG_GRAPH_ENGINE_CEC
  if (cec::configured_abc().empty()) {
    std::println("skipped: no ABC (set AIG_ABC or put abc on PATH)");
    return cec::kSkipNoAbc;
  }
#endif

  // No graph loaded: everything but read fails.
  {
    GraphEngine e;
    EXPECT(!e.stats(), "stats without graph");
    EXPECT(!e.run(), "run without graph");
    EXPECT(!e.write("x.aig"), "write without graph");
    EXPECT(!e.rewrite({}), "rewrite without graph");
    EXPECT(e.finish().has_value(), "finish with nothing pending");
  }

  // read + stats on the redundant 3000-AND fixture: canonicalized on read.
  {
    GraphEngine e;
    EXPECT(e.read(kDir / "shared_dup.aag").has_value(), "read aag");
    auto s = e.stats();
    EXPECT(s.has_value() && s->ands == 3 && s->pis == 3 && s->pos == 5, "shared_dup stats");
    EXPECT(!e.read(kDir / "does_not_exist.aig"), "missing file");
    EXPECT(e.stats().has_value() && e.stats()->ands == 3, "graph kept after failed read");
    EXPECT(e.run().has_value(), "run succeeds");
  }

  // A fake device backend: rewrite records the bound and applies `transform`.
  struct Fake {
    std::optional<Aig> device;
    std::vector<std::uint32_t> bounds;
    bool zero = false;
    std::function<cli::Result<Aig>(const Aig&)> transform = [](const Aig& g) { return g; };
    GraphEngine engine() {
      return GraphEngine(GraphEngine::DeviceBackend{
          .rewrite = [this](const Aig* in, std::uint32_t bound, std::uint32_t,
                            bool zero_gain) -> cli::Result<GraphEngine::RewriteSummary> {
            bounds.push_back(bound);
            zero = zero_gain;
            auto next = transform(in ? *in : *device);
            if (!next) return std::unexpected(next.error());
            device = std::move(*next);
            return GraphEngine::RewriteSummary{device->num_ands(), depth(*device)};
          },
          .download = [this]() -> cli::Result<Aig> { return *device; },
          .reset = [this] { device.reset(); },
      });
    }
  };

  // --max-depth resolution.
  {
    Fake fake;
    auto e = fake.engine();
    EXPECT(e.read(kDir / "redundant.aig").has_value(), "read redundant");
    const auto s = e.stats();
    EXPECT(s.has_value(), "stats");
    if (!s) return 1;
    const std::uint32_t depth0 = static_cast<std::uint32_t>(s->depth);
    EXPECT(e.rewrite({}).has_value(), "rewrite default");
    EXPECT(!fake.bounds.empty() && fake.bounds.back() == depth0, "default D = max(read, current)");
    EXPECT(e.rewrite({.max_depth = depth0 + 5}).has_value(), "rewrite explicit");
    EXPECT(!fake.bounds.empty() && fake.bounds.back() == depth0 + 5, "explicit D");
    auto bad = e.rewrite({.max_depth = depth0 - 1});
    EXPECT(!bad && bad.error().find("below the current depth") != std::string::npos,
           "D below current depth is an error");
    EXPECT(fake.bounds.size() == 2, "rewrite not run on error");
    EXPECT(e.rewrite({.max_depth = std::nullopt, .rounds = 1, .zero_gain = true}).has_value() &&
               fake.zero,
           "zero_gain reaches the device");
  }

  // Default D uses the depth at the last read when the graph got shallower.
  {
    Fake fake;
    bool shallow = false;
    fake.transform = [&](const Aig& g) -> cli::Result<Aig> {
      if (!shallow) return g;
      // Replace by a single AND of the first two PIs (depth 1).
      Aig h = Aig::with_inputs(g.num_pis);
      Lit a = h.add_and(h.pi_lit(0), h.pi_lit(1));
      for (std::size_t i = 0; i < g.pos.size(); ++i) h.add_po(a);
      return h;
    };
    auto e = fake.engine();
    EXPECT(e.read(kDir / "redundant.aig").has_value(), "read");
    auto s0 = e.stats();
    if (!s0) return 1;
    const std::uint32_t d0 = static_cast<std::uint32_t>(s0->depth);
    shallow = true;
    EXPECT(e.rewrite({}).has_value(), "shallow rewrite");
    EXPECT(e.stats() && e.stats()->depth == 1, "graph replaced");
    shallow = false;
    EXPECT(e.rewrite({}).has_value(), "second rewrite");
    EXPECT(!fake.bounds.empty() && fake.bounds.back() == d0, "default D keeps depth at last read");
    EXPECT(!e.rewrite({.max_depth = 0}), "D=0 below depth 1");
  }

  // A failing pass keeps the previous snapshot; passes without a device callback report it.
  {
    Fake fake;
    fake.transform = [](const Aig&) -> cli::Result<Aig> {
      return std::unexpected(std::string("boom"));
    };
    auto e = fake.engine();
    EXPECT(e.read(kDir / "and2.aig").has_value(), "read");
    auto r = e.rewrite({});
    EXPECT(!r && r.error() == "boom", "error propagated");
    EXPECT(e.stats() && e.stats()->ands == 1, "snapshot kept");
    auto missing = e.fraig({}, nullptr);
    EXPECT(!missing && missing.error() == "fraig is not available", "missing device pass");
    EXPECT(!e.checkpoint("a"), "checkpoint needs the device");
  }

  // read -> write -> CEC against the original, for each fixture with a binary.
  {
    const auto out_dir = std::filesystem::current_path() /
#ifdef AIG_GRAPH_ENGINE_CEC
        "graph_engine_cec_out";
#else
        "graph_engine_out";
#endif
    std::filesystem::create_directories(out_dir);
    for (const char* name : {"and2", "const_neg", "shared_dup", "nontopo", "redundant"}) {
      GraphEngine e;
      const auto in = kDir / (std::string(name) + ".aig");
      const auto out = out_dir / (std::string(name) + ".aig");
      EXPECT(e.read(in).has_value(), name);
      EXPECT(e.write(out).has_value(), name);
#ifdef AIG_GRAPH_ENGINE_CEC
      auto cec = cec::check_equivalence(in, out);
      EXPECT(cec.passed(), std::string(name) + ": " + cec.detail);
#endif
    }
    GraphEngine e;
    EXPECT(e.read(kDir / "and2.aig").has_value(), "read and2");
    EXPECT(!e.write(out_dir / "no_such_dir" / "x.aig").has_value(), "write to bad path");

    // Only writes download a resident snapshot. A new read replaces it, and
    // a failed read or rewrite leaves the current snapshot available.
    std::optional<Aig> device;
    unsigned uploads = 0, continues = 0, downloads = 0, resets = 0;
    bool fail = false;
    GraphEngine resident(GraphEngine::DeviceBackend{
        .rewrite = [&](const Aig* in, std::uint32_t bound, std::uint32_t rounds,
                       bool zero) -> cli::Result<GraphEngine::RewriteSummary> {
          if (fail) return std::unexpected(std::string("device rewrite failed"));
          if (in) {
            ++uploads;
            EXPECT(!device, "new input does not see an old device graph");
            if (uploads == 1)
              EXPECT(bound == depth(*in) && rounds == 0 && zero, "device receives command options");
            device = *in;
          } else {
            ++continues;
            if (!device) return std::unexpected(std::string("no device graph"));
          }
          return GraphEngine::RewriteSummary{device->num_ands(), depth(*device)};
        },
        .download = [&]() -> cli::Result<Aig> {
          ++downloads;
          if (!device) return std::unexpected(std::string("no device graph"));
          return *device;
        },
        .reset = [&] {
          ++resets;
          device.reset();
        },
    });
    EXPECT(resident.read(kDir / "shared_dup.aag").has_value(), "read first resident input");
    EXPECT(resident.rewrite({.max_depth = std::nullopt, .rounds = 0, .zero_gain = true}).has_value(),
           "device rewrite to convergence");
    EXPECT(resident.stats() && resident.stats()->ands == 3 && downloads == 0, "stats use metadata");
    EXPECT(!resident.read(kDir / "does_not_exist.aig"), "failed read leaves device graph");
    fail = true;
    EXPECT(!resident.rewrite({}), "device rewrite error propagated");
    fail = false;
    EXPECT(resident.run().has_value(), "run sees device graph");
    const auto resident_output = out_dir / "resident.aig";
    EXPECT(resident.write(resident_output).has_value(), "write downloads device graph");
    const auto saved = read_aiger_file(resident_output);
    EXPECT(saved && device && *saved == *device, "write used the committed graph");
    EXPECT(resident.rewrite({}).has_value(), "rewrite after stats and write resumes on device");
    EXPECT(uploads == 1 && continues == 1 && downloads == 1 && resets == 0,
           "failed read and write leave residency intact");
    EXPECT(resident.read(kDir / "and2.aig").has_value(), "read second resident input");
    EXPECT(resets == 1 && !device, "new read invalidates device snapshot");
    EXPECT(resident.stats() && resident.stats()->ands == 1, "stats sees second input");
    EXPECT(resident.write(resident_output).has_value() && downloads == 1,
           "write sees second host input");
    const auto saved_new = read_aiger_file(resident_output);
    EXPECT(saved_new && saved_new->num_pis == 2 && saved_new->num_ands() == 1,
           "write after read uses new graph");
    EXPECT(resident.rewrite({}).has_value() && uploads == 2 && device && device->num_ands() == 1,
           "rewrite uses second input");

    GraphEngine stats_only(GraphEngine::DeviceBackend{
        .rewrite = [](const Aig* in, std::uint32_t, std::uint32_t, bool)
            -> cli::Result<GraphEngine::RewriteSummary> {
          return GraphEngine::RewriteSummary{in->num_ands(), depth(*in)};
        },
        .download = {},
        .reset = {},
    });
    EXPECT(stats_only.read(kDir / "shared_dup.aag").has_value(), "read stats-only input");
    EXPECT(stats_only.rewrite({}).has_value(), "rewrite without optional callbacks");
    auto unavailable = stats_only.write(resident_output);
    EXPECT(!unavailable && unavailable.error() == "device download is not available",
           "missing download reports an error");
    EXPECT(stats_only.read(kDir / "and2.aig").has_value(), "read without a reset callback");
    EXPECT(stats_only.stats() && stats_only.stats()->ands == 1, "read replaces resident stats");
  }

  if (failures == 0) std::println("graph engine ok");
  return failures == 0 ? 0 : 1;
}
