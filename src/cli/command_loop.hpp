#pragma once

#include <functional>
#include <iosfwd>
#include <string>
#include <string_view>
#include <vector>

#include "engine.hpp"

namespace aig::cli {

enum class Mode {
  batch,        // aig -f <script>: stop at the first error
  interactive,  // aig: keep going after errors
};

struct LoopOptions {
  Mode mode = Mode::interactive;
  bool prompt = false;  // print a prompt to `err` before each line (stdin is a terminal)
  std::function<void()> before_read{};  // called before each line is read
};

// Splits a command line on whitespace; "double quoted" text forms one token.
// Returns an error for an unterminated quote.
Result<std::vector<std::string>> tokenize(std::string_view line);

// What a command may read about the loop that runs it.
struct CommandContext {
  double last_ms = 0;  // wall time of the previous command; 0 before the first
};

// Executes one command line (no comment/blank handling). Command output goes
// to `out` before the marker; the marker is not printed here.
Result<> execute(Engine& engine, const std::vector<std::string>& tokens, std::ostream& out,
                 const CommandContext& context = {});

// Reads commands until EOF (or the first error in batch mode), printing one
// `ok` / `error: <msg>` marker per command and flushing after each marker.
// Returns the process exit status: 0 when every command and the final
// pending-work flush succeeded, 1 otherwise.
int run_command_loop(Engine& engine, std::istream& in, std::ostream& out, std::ostream& err,
                     const LoopOptions& options);

}  // namespace aig::cli
