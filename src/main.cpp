// aig: `aig -f <script>` runs a batch script, `aig` reads commands from stdin.
#include <CLI/CLI.hpp>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <unistd.h>

#include "command_loop.hpp"
#include "engine.hpp"
#include "rewrite/rewrite.hpp"
#ifdef AIG_ENABLE_CUDA
#include "gpu/rewrite.hpp"
#endif

int main(int argc, char** argv) {
  CLI::App app("AIG optimizer", "aig");
  std::string script;
  auto* file_option = app.add_option("-f,--file", script, "Run commands from a script (batch mode)");
  std::uint32_t threads = 0;
  app.add_option("-t,--threads", threads, "Maximum CPU threads (default: all available)")
      ->check(CLI::PositiveNumber);
  std::string backend = "cpu";
  app.add_option("--backend", backend, "Rewrite backend (cpu or gpu)")
      ->check(CLI::IsMember({"cpu", "gpu"}));
  CLI11_PARSE(app, argc, argv);

  std::optional<aig::RewriteEngine> cpu;
#ifdef AIG_ENABLE_CUDA
  std::optional<aig::gpu::RewriteEngine> gpu;
  if (backend == "gpu") gpu.emplace(threads);
#else
  if (backend == "gpu") {
    std::cerr << "aig: error: GPU backend requires a CUDA-enabled build\n";
    return 1;
  }
#endif
  if (backend == "cpu") cpu.emplace(threads);
  aig::cli::GraphEngine engine(
      [&](const aig::Aig& g, std::uint32_t max_depth, bool zero_gain)
          -> aig::cli::Result<aig::Aig> {
#ifdef AIG_ENABLE_CUDA
        auto r = gpu ? gpu->round(g, max_depth, nullptr, zero_gain)
                     : cpu->round(g, max_depth, nullptr, zero_gain);
#else
        auto r = cpu->round(g, max_depth, nullptr, zero_gain);
#endif
        if (!r) return std::unexpected(r.error().message);
        return std::move(*r);
      });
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
