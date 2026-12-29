#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <iosfwd>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace aig::run {

enum class Device { automatic, cpu, gpu };

// Intersection over all commands, including their options and input limits.
struct Capabilities {
  bool cpu, gpu;
};

struct Work {
  std::uint64_t ands, inputs;
  // Independently evaluable candidates on the same snapshot, not a retry limit.
  std::optional<std::uint64_t> candidates;
};

struct Range {
  std::uint64_t low, high;
  bool contains(std::uint64_t n) const { return low <= n && n <= high; }
};
struct Window {
  Range ands, inputs, candidates;
};
using Thresholds = std::map<std::string, std::vector<Window>>;

// One inclusive window per line: plan=lo:hi,lo:hi,lo:hi (ANDs, inputs, candidates).
// No windows for a plan means keep its existing device preference.
Thresholds thresholds(std::istream& input);

struct Decision {
  Device device;
  std::string reason;
};

// Called once before execution. The probe returns an empty string on success,
// otherwise the reason the GPU cannot be used. No execution-time retry.
std::expected<Decision, std::string> choose(Device request, Capabilities supported, Work work,
                                          std::span<const Window> windows,
                                          const std::function<std::string()>& probe);

}  // namespace aig::run
