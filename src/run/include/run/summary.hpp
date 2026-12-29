#pragma once

#include <chrono>
#include <filesystem>
#include <variant>

#include "aig/aig.hpp"
#include "run/policy.hpp"

namespace aig::run {

using Setting = std::variant<bool, std::int64_t, std::uint64_t, double, std::string>;
using Settings = std::map<std::string, Setting>;

struct Step {
  std::string command, implementation;
  unsigned threads;
  Settings settings;
};

class Summary {
 public:
  Device requested = Device::automatic;
  std::optional<Decision> decision;  // unset if startup failed
  std::vector<std::string> inputs;
  std::uint64_t seed = 1;
  Settings settings;
  std::vector<Step> steps;
  std::string error;

  // The caller supplies the verification outcome. Only successful writes
  // are reported. Paths in the summary are relative to the output directory.
  Result<void> save(const std::filesystem::path& path, const Aig& net, bool verified,
                    std::string reason = {});
  Result<void> write(const std::filesystem::path& path) const;

 private:
  struct Output {
    std::filesystem::path file;
    unsigned depth, ands;
    bool verified;
    std::string reason;
  };
  std::vector<Output> results_;
  std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
  double cpu_start_ = cpu_seconds();
  static double cpu_seconds();
};

}  // namespace aig::run
