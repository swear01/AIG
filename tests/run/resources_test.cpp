#include "run/resources.hpp"

#include <filesystem>
#include <fstream>
#include <unistd.h>

int main() {
  namespace fs = std::filesystem;
  using namespace aig::run;
  const auto root = fs::temp_directory_path() / ("aig-limits-" + std::to_string(getpid()));
  if (!fs::create_directory(root)) return 1;
  const auto leaf = root / "leaf";
  fs::create_directory(leaf);
  std::ofstream(root / "cpu.max") << "250000 100000\n";
  std::ofstream(root / "memory.max") << "800000000\n";
  std::ofstream(root / "memory.current") << "400000000\n";
  std::ofstream(leaf / "cpu.max") << "max 100000\n";
  std::ofstream(leaf / "memory.max") << "1000000000\n";
  std::ofstream(leaf / "memory.current") << "10000000\n";
  Resources limits{16, 2000000000};
  if (limits.cgroup_limit != UINT64_MAX) return 6;
  limits.constrain(root, "leaf");
  if (limits.cgroup_limit != 800000000) return 7;
  if (limits.cores != 2 || limits.available != 400000000) return 2;
  std::ofstream(leaf / "cpu.max") << "90000 100000\n";
  std::ofstream(leaf / "memory.current") << "1100000000\n";
  limits.constrain(root, "leaf");
  std::ofstream(leaf / "memory.max") << "600000000\n";
  fs::remove(leaf / "memory.current");
  Resources raw{4, UINT64_MAX};
  raw.constrain(root, "/leaf");
  fs::remove_all(root);
  if (raw.cgroup_limit != 600000000 || raw.available != 400000000) return 8;
  if (limits.cores != 1 || limits.available != 0) return 3;

  Resources four{4, 4ULL << 30};
  if (four.workers(0, 0, 1ULL << 30) != 3 ||
      four.workers(1, 0, 1ULL << 30) != 1 ||
      four.workers(8, 0, 1ULL << 20) != 4 ||
      four.workers(0, 4ULL << 30, 1ULL << 20) != 0 ||
      four.memory_workers(four.memory_budget(), 1) != 0 ||
      four.memory_workers(four.memory_budget() - 1, 1) != 1) return 4;
  const auto host = resources();
  if (!host.cores || host.available == UINT64_MAX) return 5;
}
