// aig: `aig -f <script>` runs a batch script, `aig` reads commands from stdin.
#include <CLI/CLI.hpp>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>

#include "command_loop.hpp"
#include "engine.hpp"
#include "rewrite/rewrite.hpp"

int main(int argc, char** argv) {
  CLI::App app("AIG optimizer", "aig");
  std::string script;
  auto* file_option = app.add_option("-f,--file", script, "Run commands from a script (batch mode)");
  std::uint32_t threads = 0;
  app.add_option("-t,--threads", threads, "Maximum CPU threads (default: all available)")
      ->check(CLI::PositiveNumber);
  CLI11_PARSE(app, argc, argv);

  aig::RewriteEngine rewriter(threads);
  aig::cli::GraphEngine engine(
      [&rewriter](const aig::Aig& g, std::uint32_t max_depth, bool zero_gain) -> aig::cli::Result<aig::Aig> {
        auto r = rewriter.round(g, max_depth, nullptr, zero_gain);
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
