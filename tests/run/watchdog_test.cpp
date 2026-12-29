// The trusted parallel search must use one CPU clock. Reproduce the
// failure deterministically by making an independent kernel cutoff fire
// before CLOCK_PROCESS_CPUTIME_ID reaches its deadline.
#include <atomic>
#include <csignal>
#include <stdexcept>
#include <string_view>
#include <sys/resource.h>
#include "internal.hpp"

int main() {
  using namespace aig::run;
  rlimit inherited{};
  if (getrlimit(RLIMIT_CPU, &inherited)) return 1;
  Options options;
  options.commands = "search";
  options.seconds = 10;
  options.cpu = 0.1;
  const auto burn = [=]() -> int {
    rlimit cap{};
    if (getrlimit(RLIMIT_CPU, &cap)) return 1;
    if (cap.rlim_max < inherited.rlim_max) raise(SIGKILL);
    for (;;) std::atomic_signal_fence(std::memory_order_seq_cst);
  };
  const auto usage = supervise(options, {}, burn, [](auto) {});
  if (!usage.expired || usage.cpu <= 0) return 2;

  // Don't turn an unrelated signal into a successful timeout.
  try {
    supervise(options, {}, [] { return raise(SIGKILL); }, [](auto) {});
    return 3;
  } catch (const std::runtime_error& e) {
    if (!std::string_view(e.what()).contains("signal 9")) return 4;
  }
}
