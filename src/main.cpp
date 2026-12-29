// aig run executes a flow. With no subcommand, read from stdin.
#include <CLI/CLI.hpp>

#include <cstdint>
#include <iostream>
#include <optional>
#include <poll.h>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#ifdef AIG_HAS_RUN
#include "entry.hpp"
#include <string_view>
#endif

#include "command_loop.hpp"
#include "engine.hpp"
#include "gpu_backend.hpp"

int main(int argc, char** argv) {
#ifdef AIG_HAS_RUN
  if (argc > 1 && std::string_view(argv[1]) == "run")
    return aig::run::command(argc - 2, argv + 2);
#endif
  CLI::App app("AIG optimizer. For batch flows see: aig run --help", "aig");
  std::uint32_t threads = 0;
  app.add_option("-t,--threads", threads,
                 "Maximum CPU threads of the fraig SAT stage (default: all available)")
      ->check(CLI::PositiveNumber);
  CLI11_PARSE(app, argc, argv);

  using aig::cli::GraphEngine;
  aig::gpu::RewriteEngine gpu;
  GraphEngine engine(aig::cli::gpu_backend(gpu, threads));
  // Without the shared stdio buffer, std::cin knows which lines it has already read ahead.
  std::ios::sync_with_stdio(false);
  return aig::cli::run_command_loop(engine, std::cin, std::cout, std::cerr,
                                    {.prompt = ::isatty(STDIN_FILENO) == 1,
                                     // While no command is waiting, other processes can use
                                     // the device memory the last pass freed.
                                     .before_read = [&] {
                                       if (std::cin.rdbuf()->in_avail() > 0) return;
                                       pollfd input{STDIN_FILENO, POLLIN, 0};
                                       if (::poll(&input, 1, 0) == 0) gpu.release_unused_memory();
                                     }});
}
