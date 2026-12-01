// aig: `aig -f <script>` runs a batch script, `aig` reads commands from stdin.
#include <CLI/CLI.hpp>

#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>

#include "command_loop.hpp"
#include "engine.hpp"

int main(int argc, char** argv) {
  CLI::App app("AIG optimizer", "aig");
  std::string script;
  app.add_option("-f,--file", script, "Run commands from a script (batch mode)");
  CLI11_PARSE(app, argc, argv);

  aig::cli::StubEngine engine;
  if (app.count("-f") > 0) {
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
