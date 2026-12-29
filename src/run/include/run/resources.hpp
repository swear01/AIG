#pragma once

#include <cstdint>
#include <filesystem>

namespace aig::run {

struct Resources {
  unsigned cores;
  std::uint64_t available;
  // Minimum finite ancestor limit before accounting for current usage.
  std::uint64_t cgroup_limit = UINT64_MAX;

  // Apply every ancestor's limits, up to and including the controller mount.
  void constrain(const std::filesystem::path& mount, const std::filesystem::path& group);

  // Estimates include working storage and graph growth. Leave a further
  // 10% for allocation granularity and changes in available memory.
  std::uint64_t memory_budget() const { return available - available / 10; }

  // Memory alone, for callers whose explicit thread count is part of the algorithm.
  std::uint64_t memory_workers(std::uint64_t shared, std::uint64_t per_worker) const;

  // requested=0 means automatic. Return 0 if even one worker would exceed
  // the memory budget.
  unsigned workers(unsigned requested, std::uint64_t shared, std::uint64_t per_worker) const;
};

// Linux affinity (including cpusets), host memory, cgroup and address space limits.
Resources resources();

}  // namespace aig::run
