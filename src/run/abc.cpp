#include "run/abc.hpp"

#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <system_error>
#include <string_view>
#include <unistd.h>

namespace aig::cec {
std::string configured_abc() {
  if (const char* env = std::getenv("AIG_ABC"); env && *env) return env;
  const char* path = std::getenv("PATH");
  if (!path) return {};
  std::istringstream dirs(path);
  for (std::string dir; std::getline(dirs, dir, ':');) {
    if (dir.empty()) continue;
    const auto candidate = std::filesystem::path(dir) / "abc";
    std::error_code ec;
    if (std::filesystem::is_regular_file(candidate, ec) && ::access(candidate.c_str(), X_OK) == 0)
      return candidate.string();
  }
  return {};
}

Verdict classify_output(const std::string& output) {
  std::istringstream lines(output);
  std::string line;
  bool equivalent = false;
  bool different = false;
  auto is_phrase = [](const std::string& s, std::string_view phrase) {
    return s.starts_with(phrase) && (s.size() == phrase.size() || s[phrase.size()] == ' ' || s[phrase.size()] == '.');
  };
  while (std::getline(lines, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    // Boundary check: "Networks are equivalent: Cannot open ..." is not a verdict.
    if (is_phrase(line, "Networks are equivalent")) equivalent = true;
    if (is_phrase(line, "Networks are NOT EQUIVALENT")) different = true;
  }
  if (different) return Verdict::not_equivalent;
  if (equivalent) return Verdict::equivalent;
  return Verdict::undecided;
}

}  // namespace aig::cec
