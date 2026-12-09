// aig: `aig -f <script>` runs a batch script, `aig` reads commands from stdin.
#include <CLI/CLI.hpp>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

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
          .preserve_levels = options.preserve_levels,
          .odc_levels = options.odc_levels};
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
    gpu.emplace();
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
        .fraig = [&](const aig::Aig* g, std::uint32_t max_depth,
                     const aig::cli::FraigOptions& options, std::string* report)
            -> aig::cli::Result<GraphEngine::RewriteSummary> {
          std::vector<aig::gpu::FraigStats> rounds;
          auto r = gpu->fraig(g, max_depth,
                              {.max_leaves = options.max_leaves, .max_window = options.max_window,
                               .words = options.words, .rounds = options.rounds,
                               .conflicts = options.conflicts, .threads = threads},
                              report ? &rounds : nullptr);
          if (report) {
            std::ostringstream text;
            const auto ms = [](std::uint64_t ns) { return static_cast<double>(ns) / 1e6; };
            for (std::size_t i = 0; i < rounds.size(); ++i) {
              const auto& s = rounds[i];
              text << "fraig: round=" << i + 1 << " ands=" << s.ands_before << "->" << s.ands_after
                   << " candidates=" << s.candidates << " proved=" << s.proved
                   << " refuted=" << s.refuted << " unknown=" << s.unknown
                   << " pre_refuted=" << s.pre_refuted << " patterns=" << s.patterns << " justified=" << s.justified << " split=" << s.split
                   << " sat_calls=" << s.sat_calls << " sat_proved=" << s.sat_proved
                   << " sat_refuted=" << s.sat_refuted << " sat_open=" << s.sat_open
                   << " sat_waves=" << s.sat_waves << " sat_cancelled=" << s.sat_cancelled << " sat_heads=" << s.sat_heads << " sat_patterns=" << s.sat_patterns
                   << " merged=" << s.merged
                   << " simulate_ms=" << ms(s.simulate_ns) << " classes_ms=" << ms(s.classes_ns) << " pre_ms=" << ms(s.pre_ns)
                   << " prove_ms=" << ms(s.prove_ns) << " sat_ms=" << ms(s.sat_ns)
                   << " refine_ms=" << ms(s.refine_ns) << " commit_ms=" << ms(s.commit_ns)
                   << " total_ms=" << ms(s.total_ns) << '\n';
            }
            *report = text.str();
          }
          if (!r) return std::unexpected(r.error().message);
          return GraphEngine::RewriteSummary{r->ands, r->depth};
        },
        .sop_balance = [&](const aig::Aig* g, std::uint32_t max_depth,
                           const aig::cli::SopBalanceOptions& options, std::string* report)
            -> aig::cli::Result<GraphEngine::RewriteSummary> {
          std::vector<aig::gpu::SopBalanceStats> rounds;
          auto r = gpu->sop_balance(g, max_depth, {.relax = options.relax, .rounds = options.rounds},
                                    report ? &rounds : nullptr);
          if (report) {
            std::ostringstream text;
            const auto ms = [](std::uint64_t ns) { return static_cast<double>(ns) / 1e6; };
            for (std::size_t i = 0; i < rounds.size(); ++i) {
              const auto& s = rounds[i];
              text << "rewrite -d: round=" << i + 1 << " ands=" << s.ands_before << "->"
                   << s.ands_after << " depth=" << s.depth_before << "->" << s.depth_after
                   << " best=" << s.best_depth << " target=" << s.target
                   << " cost_required=" << s.cost_required
                   << " cost_recovered=" << s.cost_recovered << " cover="
                   << (s.cover == 2 ? "recovered" : s.cover == 1 ? "required" : "none")
                   << " rebuilt=" << s.rebuilt << " select_ms=" << ms(s.select_ns) << " commit_ms=" << ms(s.commit_ns)
                   << " total_ms=" << ms(s.total_ns) << '\n';
            }
            *report = text.str();
          }
          if (!r) return std::unexpected(r.error().message);
          return GraphEngine::RewriteSummary{r->ands, r->depth};
        },
        .adopt = [&](const aig::Aig& g) -> aig::cli::Result<GraphEngine::RewriteSummary> {
          auto r = gpu->adopt(g);
          if (!r) return std::unexpected(r.error().message);
          return GraphEngine::RewriteSummary{r->ands, r->depth};
        },
        .checkpoint = [&](const std::string& name) -> aig::cli::Result<> {
          auto r = gpu->checkpoint(name);
          if (!r) return std::unexpected(r.error().message);
          return {};
        },
        .restore = [&](const std::string& name) -> aig::cli::Result<GraphEngine::RewriteSummary> {
          auto r = gpu->restore(name);
          if (!r) return std::unexpected(r.error().message);
          return GraphEngine::RewriteSummary{r->ands, r->depth};
        },
        .discard = [&](const std::string& name) -> aig::cli::Result<> {
          auto r = gpu->discard(name);
          if (!r) return std::unexpected(r.error().message);
          return {};
        },
        .checkpoints = [&]() {
          aig::cli::CheckpointList list;
          for (const auto& c : gpu->checkpoints()) {
            using enum aig::gpu::CheckpointInfo::Storage;
            list.lines.push_back({.name = c.name, .ands = c.ands, .depth = c.depth,
                                  .bytes = c.bytes,
                                  .storage = c.storage == live ? "live"
                                             : c.storage == full ? "full" : "delta"});
          }
          list.total_bytes = gpu->checkpoint_bytes();
          if (auto g = gpu->published_shape())
            list.graph_bytes = sizeof(aig::Lit) * (2 * std::uint64_t{g->nodes} + g->pos);
          return list;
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
