#include "run/policy.hpp"

#include <algorithm>
#include <charconv>
#include <istream>
#include <stdexcept>
#include <string_view>

namespace aig::run {

Thresholds thresholds(std::istream& input) {
  Thresholds result;
  unsigned number = 0;
  for (std::string line; std::getline(input, line);) {
    ++number;
    const auto bad = [&] {
      throw std::invalid_argument("invalid GPU threshold at line " + std::to_string(number));
    };
    std::string_view row(line);
    row = row.substr(0, row.find('#'));
    if (row.find_first_not_of(" \t\r") == row.npos) continue;
    row.remove_prefix(row.find_first_not_of(" \t"));
    row = row.substr(0, row.find_last_not_of(" \t\r") + 1);
    const auto at = row.find('=');
    if (!at || at == row.npos) bad();
    const auto name = row.substr(0, at);
    if (name.find_first_of(" \t,:") != name.npos) bad();
    row.remove_prefix(at + 1);
    const auto read = [&](char delimiter) {
      std::uint64_t n{};
      const auto [end, ec] = std::from_chars(row.data(), row.data() + row.size(), n);
      if (ec != std::errc{}) bad();
      row.remove_prefix(end - row.data());
      if (delimiter) {
        if (!row.starts_with(delimiter)) bad();
        row.remove_prefix(1);
      }
      return n;
    };
    const auto range = [&](char delimiter) {
      const Range r{read(':'), read(delimiter)};
      if (r.high < r.low) bad();
      return r;
    };
    const Window window{range(','), range(','), range(0)};
    if (!row.empty()) bad();
    result[std::string(name)].push_back(window);
  }
  if (input.bad() || !input.eof()) throw std::runtime_error("cannot read GPU thresholds");
  return result;
}

std::expected<Decision, std::string> choose(Device request, Capabilities supported, Work work,
                                          std::span<const Window> windows,
                                          const std::function<std::string()>& probe) {
  if (request == Device::cpu) {
    if (!supported.cpu) return std::unexpected("plan has no CPU implementation");
    return Decision{Device::cpu, "CPU requested"};
  }
  if (!supported.gpu) {
    if (request == Device::gpu) return std::unexpected("plan has no GPU implementation");
    if (!supported.cpu) return std::unexpected("no device supports the entire plan");
    return Decision{Device::cpu, "CPU-only plan"};
  }
  const bool can_choose = request == Device::automatic && supported.cpu;
  if (can_choose && !windows.empty()) {
    if (!work.candidates) return Decision{Device::cpu, "unknown candidate count"};
    const bool matches = std::ranges::any_of(windows, [&](const Window& w) {
      return w.ands.contains(work.ands) && w.inputs.contains(work.inputs) &&
             w.candidates.contains(*work.candidates);
    });
    if (!matches) return Decision{Device::cpu, "outside measured GPU windows"};
  }
  if (const auto reason = probe(); !reason.empty()) {
    if (!can_choose) return std::unexpected(reason);
    return Decision{Device::cpu, reason};
  }
  if (request == Device::gpu) return Decision{Device::gpu, "GPU requested"};
  if (!supported.cpu) return Decision{Device::gpu, "GPU-only plan"};
  return Decision{Device::gpu, windows.empty() ? "existing GPU default" : "measured GPU window"};
}

}  // namespace aig::run
