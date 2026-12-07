// aig: `aig -f <script>` runs a batch script, `aig` reads commands from stdin.
#include <CLI/CLI.hpp>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <unistd.h>

#include "command_loop.hpp"
#include "engine.hpp"
#include "refactor/refactor.hpp"
#include "resub/resub.hpp"
#include "rewrite/rewrite.hpp"
#ifdef AIG_ENABLE_CUDA
#include "gpu/rewrite.hpp"
#endif

namespace {

aig::ResubSearchOptions resub_search_options(const aig::cli::ResubOptions& options) {
  return {.max_leaves = options.max_leaves,
          .max_new_nodes = options.max_new_nodes,
          .zero_gain = options.zero_gain,
          .preserve_levels = options.preserve_levels};
}

}  // namespace

int main(int argc, char** argv) {
  CLI::App app("AIG optimizer", "aig");
  std::string script;
  auto* file_option = app.add_option("-f,--file", script, "Run commands from a script (batch mode)");
  std::uint32_t threads = 0;
  app.add_option("-t,--threads", threads, "Maximum CPU threads (default: all available)")
      ->check(CLI::PositiveNumber);
  std::string backend = "cpu";
  app.add_option("--backend", backend, "Optimization backend (cpu or gpu)")
      ->check(CLI::IsMember({"cpu", "gpu"}));
  CLI11_PARSE(app, argc, argv);

  std::optional<aig::RewriteEngine> cpu;
#ifdef AIG_ENABLE_CUDA
  std::optional<aig::gpu::RewriteEngine> gpu;
#else
  if (backend == "gpu") {
    std::cerr << "aig: error: GPU backend requires a CUDA-enabled build\n";
    return 1;
  }
#endif
  using aig::cli::GraphEngine;
  std::optional<aig::RefactorEngine> refactor;
  const GraphEngine::RefactorFn refactor_round = [&](const aig::Aig& g, std::uint32_t max_depth,
                                                     unsigned max_leaves, bool zero_gain)
      -> aig::cli::Result<aig::Aig> {
    auto r = refactor->round(g, max_depth, max_leaves, zero_gain);
    if (!r) return std::unexpected(r.error().message);
    return std::move(*r);
  };
  std::optional<aig::ResubEngine> resub;
  GraphEngine engine;
  if (backend == "cpu") {
    cpu.emplace(threads);
    refactor.emplace(threads);
    resub.emplace(threads);
    engine = GraphEngine([&](const aig::Aig& g, std::uint32_t max_depth, bool zero_gain)
                             -> aig::cli::Result<aig::Aig> {
      auto r = cpu->round(g, max_depth, nullptr, zero_gain);
      if (!r) return std::unexpected(r.error().message);
      return std::move(*r);
    }, refactor_round);
    engine.set_resub([&](const aig::Aig& g, std::uint32_t max_depth, const aig::cli::ResubOptions& options)
               -> aig::cli::Result<aig::Aig> {
      auto r = resub->round(g, max_depth, resub_search_options(options));
      if (!r) return std::unexpected(r.error().message);
      return std::move(*r);
    });
  }
#ifdef AIG_ENABLE_CUDA
  else {
    gpu.emplace(threads);
    aig::gpu::RewriteEngine::CutControls controls;
    bool controls_ok = true;
    const auto flag = [&](const char* name) {
      const char* value = std::getenv(name);
      if (!value) return false;
      if (value[0] == '0' && value[1] == '\0') return false;
      if (value[0] == '1' && value[1] == '\0') return true;
      std::cerr << "aig: error: " << name << " must be 0 or 1\n";
      controls_ok = false;
      return false;
    };
    controls.force_alap = flag("AIG_CUT_ALAP_FORCE");
    controls.force_asap = flag("AIG_CUT_ASAP");
    controls.recycle = !flag("AIG_NO_RECYCLE");
    controls.pool_stats = flag("AIG_CUT_POOL_STATS");
    controls.match_hash = flag("AIG_CUT_MATCH_HASH");
    if (controls.force_alap && controls.force_asap) {
      std::cerr << "aig: error: AIG_CUT_ALAP_FORCE and AIG_CUT_ASAP cannot both be 1\n";
      controls_ok = false;
    }
    if (!controls_ok) return 1;
    gpu->set_cut_controls(controls);
    engine = GraphEngine(GraphEngine::ResidentBackend{
        .rewrite = [&](const aig::Aig* g, std::uint32_t max_depth, std::uint32_t rounds,
                       bool zero_gain) -> aig::cli::Result<GraphEngine::RewriteSummary> {
          auto r = gpu->rewrite(g, max_depth, rounds, zero_gain);
          if (!r) return std::unexpected(r.error().message);
          return GraphEngine::RewriteSummary{r->ands, r->depth};
        },
        .refactor = [&](const aig::Aig* g, std::uint32_t max_depth, unsigned max_leaves,
                        bool zero_gain) -> aig::cli::Result<GraphEngine::RewriteSummary> {
          auto r = gpu->refactor(g, max_depth, max_leaves, zero_gain);
          if (!r) return std::unexpected(r.error().message);
          return GraphEngine::RewriteSummary{r->ands, r->depth};
        },
        .download = [&]() -> aig::cli::Result<aig::Aig> {
          auto r = gpu->download();
          if (!r) return std::unexpected(r.error().message);
          return std::move(*r);
        },
        .reset = [&] { gpu->reset(); },
        .balance = [&](const aig::Aig* g, std::uint32_t max_depth,
                       bool prefer_sharing) -> aig::cli::Result<GraphEngine::RewriteSummary> {
          auto r = gpu->balance(g, max_depth, prefer_sharing);
          if (!r) return std::unexpected(r.error().message);
          return GraphEngine::RewriteSummary{r->ands, r->depth};
        },
        .resub = [&](const aig::Aig* g, std::uint32_t max_depth, const aig::cli::ResubOptions& options)
            -> aig::cli::Result<GraphEngine::RewriteSummary> {
          auto r = gpu->resub(g, max_depth, resub_search_options(options));
          if (!r) return std::unexpected(r.error().message);
          return GraphEngine::RewriteSummary{r->ands, r->depth};
        },
    });
  }
#endif
  engine.set_threads(threads);
  if (file_option->count() > 0) {
    std::ifstream file(script);
    if (!file) {
      std::cerr << "aig: error: cannot open script '" << script << "'\n";
      return 1;
    }
    return aig::cli::run_command_loop(engine, file, std::cout, std::cerr,
                                      {.mode = aig::cli::Mode::batch, .prompt = false});
  }
  return aig::cli::run_command_loop(engine, std::cin, std::cout, std::cerr,
                                    {.mode = aig::cli::Mode::interactive,
                                     .prompt = ::isatty(STDIN_FILENO) == 1});
}
