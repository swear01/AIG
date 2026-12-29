#pragma once
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <functional>
#include <span>
#include <stdexcept>

#include "aig/aig.hpp"
#include "cpu/team.hpp"
#include "resub/search.hpp"
#include "search/search.hpp"

namespace aig::run {
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
constexpr size_t MiB = 1 << 20;
struct Options {
  std::string commands, source;
  fs::path library, prover;
  fs::path out = "front";
  uint64_t seed = 1, memory = 4096 * MiB;
  unsigned epochs = 0;
  double seconds = 60, cpu = 0;
  search::Options search;
  bool searching() const { return commands == "search"; }
  bool gpu = false;
  unsigned cores = 1;
  bool restrict_io = true;
  bool cgroup_memory = false;
  void set_memory_budget(uint64_t cgroup_limit, uint64_t available_budget) {
    // Compare with the user's limit before subtracting current usage. When
    // the cgroup already enforces it, don't cap worker virtual mappings.
    cgroup_memory = searching() && cgroup_limit <= memory;
    memory = std::min(memory, available_budget);
  }
};
struct Header {
  unsigned kind, inputs, ands, outputs;
};
constexpr unsigned candidate = 1, commit = 2, parallel_step = 3;
constexpr int channel = 3;
Aig resub(Aig g, unsigned bound, ResubSearchOptions opts,
          cpu::Team* team = nullptr, unsigned* used = nullptr);
int execute(const Options&, const std::vector<Aig>&);
struct TimeLimit : std::runtime_error {
  TimeLimit() : std::runtime_error("time limit") {}
};
struct Usage {
  double cpu;
  bool expired;
  double service_cpu = 0;
};
Usage supervise(const Options&, const fs::path& build_dir, const std::function<int()>& child,
                const std::function<void(std::span<const char>)>& consume);
void compile(const Options&, const fs::path&);
}  // namespace aig::run
