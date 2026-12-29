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
  options.restrict_io = false;  // Exercise CPU accounting independently of Landlock.
  options.commands = "search";
  options.seconds = 10;
  options.cpu = 0.1;
  rlimit address{};
  if (getrlimit(RLIMIT_AS, &address)) return 5;
  // Simulate an enclosing 4 GiB cgroup with some of its budget in use.
  options.set_memory_budget(4ULL << 30, 3ULL << 30);
  if (!options.cgroup_memory || options.memory != 3ULL << 30) return 6;
  const auto burn = [=]() -> int {
    rlimit cap{};
    if (getrlimit(RLIMIT_CPU, &cap)) return 1;
    if (cap.rlim_max < inherited.rlim_max) raise(SIGKILL);
    if (getrlimit(RLIMIT_AS, &cap) || cap.rlim_cur != address.rlim_cur) return 1;
    for (;;) std::atomic_signal_fence(std::memory_order_seq_cst);
  };
  const auto usage = supervise(options, {}, burn, [](auto) {});
  if (!usage.expired || usage.cpu <= 0) return 2;

  Options plugin;
  plugin.source = "plugin.cpp";
  plugin.set_memory_budget(4ULL << 30, 3ULL << 30);
  if (plugin.cgroup_memory) return 7;
  Options smaller;
  smaller.commands = "search";
  smaller.memory = 1ULL << 30;
  smaller.set_memory_budget(4ULL << 30, 3ULL << 30);
  if (smaller.cgroup_memory || smaller.memory != 1ULL << 30) return 8;
  // Don't turn an unrelated signal into a successful timeout.
  try {
    supervise(options, {}, [] { return raise(SIGKILL); }, [](auto) {});
    return 3;
  } catch (const std::runtime_error& e) {
    if (!std::string_view(e.what()).contains("signal 9")) return 4;
  }
}
