#pragma once

#include <cstdint>
#include <filesystem>

namespace aig::run {

struct Resources {
  unsigned cores;
  std::uint64_t available;

  // Apply every ancestor's limits, up to and including the controller mount.
  void constrain(const std::filesystem::path& mount, const std::filesystem::path& group);

  // Memory alone, for callers whose explicit thread count is part of the algorithm.
  std::uint64_t memory_workers(std::uint64_t shared, std::uint64_t per_worker) const;

  // requested=0 means automatic. Return 0 if even one worker would exceed
  // half the free memory; reserve the other half for growth and scratch.
  unsigned workers(unsigned requested, std::uint64_t shared, std::uint64_t per_worker) const;
};

// Linux affinity (including cpusets), host memory, cgroup and address space limits.
Resources resources();

}  // namespace aig::run
