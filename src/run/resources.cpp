#include "run/resources.hpp"

#include <algorithm>
#include <fstream>
#include <sched.h>
#include <string>
#include <sys/resource.h>
#include <unistd.h>

namespace aig::run {
namespace fs = std::filesystem;

void Resources::constrain(const fs::path& mount, const fs::path& group) {
  auto dir = mount;
  const auto path = ("/" / group).lexically_normal().relative_path();
  if (!path.empty()) dir /= path;
  for (;;) {
    std::uint64_t quota, period, cap, used;
    // "max" is not a number. v1 uses -1 for an unlimited CPU quota.
    if ((std::ifstream(dir / "cpu.max") >> quota >> period ||
         (std::ifstream(dir / "cpu.cfs_quota_us") >> quota &&
          std::ifstream(dir / "cpu.cfs_period_us") >> period)) && period)
      cores = std::min<std::uint64_t>(cores, std::max<std::uint64_t>(1, quota / period));
    const auto memory = [&](const char* limit, const char* current) {
      if (!(std::ifstream(dir / limit) >> cap)) return;
      cgroup_limit = std::min(cgroup_limit, cap);
      if (std::ifstream(dir / current) >> used)
        available = std::min(available, cap - std::min(cap, used));
    };
    memory("memory.max", "memory.current");
    memory("memory.limit_in_bytes", "memory.usage_in_bytes");
    if (dir == mount || dir == dir.parent_path()) break;
    dir = dir.parent_path();
  }
}

std::uint64_t Resources::memory_workers(std::uint64_t shared, std::uint64_t per_worker) const {
  if (shared > memory_budget()) return 0;
  if (!per_worker) return UINT64_MAX;
  return (memory_budget() - shared) / per_worker;
}

unsigned Resources::workers(unsigned requested, std::uint64_t shared, std::uint64_t per_worker) const {
  const unsigned count = requested ? std::min(cores, requested) : cores;
  return std::min<std::uint64_t>(count, memory_workers(shared, per_worker));
}

Resources resources() {
  // On very large systems an undersized mask fails with EINVAL. Stay
  // conservative rather than accidentally using all online CPUs.
  cpu_set_t mask;
  Resources r{1, UINT64_MAX};
  if (sched_getaffinity(0, sizeof mask, &mask) == 0) r.cores = CPU_COUNT(&mask);
  std::ifstream mem("/proc/meminfo");
  for (std::string key; mem >> key; mem.ignore(1024, '\n')) {
    if (key == "MemAvailable:") {
      if (std::uint64_t kb; mem >> kb) r.available = kb * 1024;
      break;
    }
  }
  rlimit limit;
  if (!getrlimit(RLIMIT_AS, &limit) && limit.rlim_cur != RLIM_INFINITY) {
    std::uint64_t pages = 0;
    std::ifstream("/proc/self/statm") >> pages;
    const std::uint64_t current = pages * sysconf(_SC_PAGESIZE);
    const std::uint64_t cap = limit.rlim_cur;
    r.available = std::min(r.available, cap - std::min(cap, current));
  }
  const fs::path root = "/sys/fs/cgroup";
  std::ifstream groups("/proc/self/cgroup");
  for (std::string line; std::getline(groups, line);) {
    const auto first = line.find(':');
    if (first == line.npos) continue;
    const auto last = line.find(':', first + 1);
    if (last == line.npos) continue;
    const auto controllers = line.substr(first + 1, last - first - 1);
    const auto path = line.substr(last + 1);
    if (controllers.empty()) {
      r.constrain(root, path);
    } else {
      const auto list = "," + controllers + ",";
      if (list.contains(",cpu,")) {
        r.constrain(root / "cpu", path);
        if (controllers != "cpu") r.constrain(root / controllers, path);
      }
      if (list.contains(",memory,")) r.constrain(root / "memory", path);
    }
  }
  if (r.available == UINT64_MAX) r.available = 0;
  return r;
}

}  // namespace aig::run
