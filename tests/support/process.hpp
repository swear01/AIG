#pragma once
// Runs a child process with fork/exec, feeding stdin and capturing
// stdout/stderr, with a wall-clock timeout. Test support only.
// stdin is best effort: if the child exits before reading everything, the
// rest is dropped without notice.

#include <chrono>
#include <optional>
#include <string>
#include <vector>

namespace aig::test {

struct ProcessResult {
  bool started = false;    // exec succeeded
  bool timed_out = false;  // killed after the timeout (exit_code and signal may be unset)
  std::optional<int> exit_code;  // set when the child exited normally
  std::optional<int> signal;     // set when the child was killed by a signal
  std::string out;
  std::string err;
  std::string error;  // harness failure; may be set even when started is true
};

ProcessResult run_process(const std::vector<std::string>& argv, const std::string& input,
                          std::chrono::milliseconds timeout);

}  // namespace aig::test
