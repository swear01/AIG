// GraphEngine: read/stats/write/run, --max-depth resolution, error paths,
// and a CEC round trip of the written file against the input.
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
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

  // A fake device backend: rewrite records the bound and applies `transform`. With
  // `with_checkpoints` it also keeps named copies of the device graph.
  struct Fake {
    std::optional<Aig> device;
    std::map<std::string, Aig> saved;
    bool with_checkpoints = false;
    bool with_adopt = true;
    bool fail_restore = false;
    bool restore_loses_graph = false;  // with fail_restore: nothing is left published
    std::vector<std::uint32_t> bounds;
    bool zero = false;
    std::function<cli::Result<Aig>(const Aig&)> transform = [](const Aig& g) { return g; };
    GraphEngine engine() {
      GraphEngine::DeviceBackend backend{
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
          .reset = [this](std::uint32_t) { device.reset(); },
      };
      if (with_checkpoints) {
        const auto summary = [](const Aig& g) {
          return GraphEngine::RewriteSummary{g.num_ands(), depth(g)};
        };
        if (with_adopt) backend.adopt = [this, summary](const Aig& g) -> cli::Result<GraphEngine::RewriteSummary> {
          device = g;
          return summary(g);
        };
        backend.checkpoint = [this](const std::string& name) -> cli::Result<> {
          if (!device) return std::unexpected(std::string("no device snapshot"));
          saved.insert_or_assign(name, *device);
          return {};
        };
        backend.restore = [this, summary](const std::string& name)
            -> cli::Result<GraphEngine::RewriteSummary> {
          auto it = saved.find(name);
          if (it == saved.end()) return std::unexpected("no checkpoint named '" + name + "'");
          device = it->second;
          if (restore_loses_graph) device.reset();
          // A failure that could not be undone: the device keeps the graph it reached.
          if (fail_restore) return std::unexpected(std::string("restore failed"));
          return summary(*device);
        };
        backend.current = [this, summary]() -> std::optional<GraphEngine::RewriteSummary> {
          if (!device) return std::nullopt;
          return summary(*device);
        };
        backend.discard = [this](const std::string& name) -> cli::Result<> {
          if (saved.erase(name) == 0) return std::unexpected("no checkpoint named '" + name + "'");
          return {};
        };
        backend.checkpoints = [this] {
          cli::CheckpointList list;
          for (const auto& [name, g] : saved)
            list.lines.push_back({.name = name, .ands = g.num_ands(), .depth = depth(g),
                                  .bytes = 1, .storage = "full"});
          list.total_bytes = list.lines.size();
          return list;
        };
      }
      return GraphEngine(std::move(backend));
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

  // Checkpoints: a host graph is adopted first; restore and discard reach the device.
  {
    Fake fake;
    fake.with_checkpoints = true;
    bool shrink = false;
    fake.transform = [&](const Aig& g) -> cli::Result<Aig> {
      if (!shrink) return g;
      Aig h = Aig::with_inputs(g.num_pis);
      for (std::size_t i = 0; i < g.pos.size(); ++i) h.add_po(h.pi_lit(0));
      return h;
    };
    auto e = fake.engine();
    EXPECT(e.read(kDir / "redundant.aig").has_value(), "read");
    const auto ands0 = e.stats()->ands;
    auto fresh = e.checkpoints();
    EXPECT(fresh && fresh->lines.empty() && fresh->graph_bytes > 0, "host graph size reported");
    EXPECT(e.checkpoint("input").has_value() && fake.device && fake.device->num_ands() == ands0,
           "checkpoint adopts the host graph");
    shrink = true;
    EXPECT(e.rewrite({}).has_value() && e.stats()->ands == 0, "graph changed");
    EXPECT(e.restore("input").has_value() && e.stats()->ands == ands0, "restore updates stats");
    auto list = e.checkpoints();
    EXPECT(list && list->lines.size() == 1 && list->lines[0].name == "input", "list");
    EXPECT(e.discard("input").has_value() && fake.saved.empty(), "discard");
    EXPECT(!e.discard("input"), "discard of a missing name fails");
    EXPECT(!e.restore("input"), "restore of a missing name fails");
    // A failed restore that left another graph published: stats describe that graph.
    EXPECT(e.rewrite({}).has_value() && e.checkpoint("small").has_value() &&
               e.stats()->ands == 0,
           "checkpoint small");
    fake.saved["big"] = *read_aiger_file(kDir / "redundant.aig");
    fake.fail_restore = true;
    EXPECT(!e.restore("big"), "restore fails");
    EXPECT(e.stats()->ands == ands0 && e.stats()->ands == fake.device->num_ands(),
           "stats follow the published graph after a failed restore");
    // A failed restore that left nothing published: no graph, not the old shape.
    EXPECT(e.checkpoint("again").has_value(), "checkpoint again");
    fake.restore_loses_graph = true;
    EXPECT(!e.restore("again"), "restore fails again");
    EXPECT(!e.stats() && !e.rewrite({}), "no graph after a failed restore that published none");
  }

  // Without adopt, a host graph cannot be checkpointed, but a device snapshot can.
  {
    Fake fake;
    fake.with_checkpoints = true;
    fake.with_adopt = false;
    auto e = fake.engine();
    EXPECT(e.read(kDir / "and2.aig").has_value(), "read");
    auto host = e.checkpoint("a");
    EXPECT(!host && host.error() == "checkpoint needs a device snapshot", "host graph needs adopt");
    EXPECT(e.rewrite({}).has_value(), "rewrite publishes a device snapshot");
    EXPECT(e.checkpoint("a").has_value() && fake.saved.contains("a"), "device snapshot saved");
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
        .reset = [&](std::uint32_t) {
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
    EXPECT(uploads == 1 && continues == 1 && downloads == 1 && resets == 1,
           "failed read and write leave residency intact");
    EXPECT(resident.read(kDir / "and2.aig").has_value(), "read second resident input");
    EXPECT(resets == 2 && !device, "new read invalidates device snapshot");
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
