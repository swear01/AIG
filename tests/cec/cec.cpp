#include "cec.hpp"

#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <system_error>
#include <string_view>
#include <unistd.h>

#include "process.hpp"

namespace aig::cec {

const char* to_string(Verdict v) {
  switch (v) {
    case Verdict::equivalent: return "equivalent";
    case Verdict::not_equivalent: return "not equivalent";
    case Verdict::undecided: return "undecided";
    case Verdict::timeout: return "timeout";
    case Verdict::abc_missing: return "ABC missing";
    case Verdict::abc_failed: return "ABC failed";
    case Verdict::bad_argument: return "bad argument";
  }
  return "?";
}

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

namespace {

// ABC splits commands on ';' and whitespace and has no escape for '"'.
bool safe_for_abc(const std::string& path) {
  for (char c : path) {
    if (c == '"' || c == ';' || c == '\n' || c == '\r' || c == '\0') return false;
  }
  return !path.empty();
}

}  // namespace

CecResult check_equivalence(const std::string& abc, const std::filesystem::path& a,
                            const std::filesystem::path& b, std::chrono::milliseconds timeout) {
  CecResult result;
  if (abc.empty()) {
    result.verdict = Verdict::abc_missing;
    result.detail = "no ABC: set AIG_ABC or put abc on PATH";
    return result;
  }
  const std::string a_path = a.string();
  const std::string b_path = b.string();
  if (!safe_for_abc(a_path) || !safe_for_abc(b_path)) {
    result.verdict = Verdict::bad_argument;
    result.detail = "path contains a character ABC cannot take";
    return result;
  }
  std::string command = "cec -n \"" + a_path + "\" \"" + b_path + "\"";
  auto run = aig::test::run_process({abc, "-c", command}, "", timeout);
  result.output = run.out;
  if (!run.err.empty()) result.output += "\n[stderr]\n" + run.err;
  if (!run.started) {
    // Only an exec failure means ABC is missing; pipe/fork failures are harness errors.
    result.verdict = run.error.starts_with("exec ") ? Verdict::abc_missing : Verdict::abc_failed;
    result.detail = run.error;
    return result;
  }
  if (run.timed_out) {
    result.verdict = Verdict::timeout;
    result.detail = "ABC did not finish in time";
    return result;
  }
  if (!run.error.empty()) {
    result.verdict = Verdict::abc_failed;
    result.detail = "harness error: " + run.error;
    return result;
  }
  if (!run.exit_code || *run.exit_code != 0) {
    result.verdict = Verdict::abc_failed;
    result.detail = run.signal ? "killed by signal " + std::to_string(*run.signal)
                               : "exit code " + std::to_string(run.exit_code.value_or(-1));
    return result;
  }
  // Only stdout carries the verdict; stderr is kept for diagnostics.
  result.verdict = classify_output(run.out);
  if (result.verdict == Verdict::undecided) result.detail = "no verdict line in ABC output";
  return result;
}

CecResult check_equivalence(const std::filesystem::path& a, const std::filesystem::path& b,
                            std::chrono::milliseconds timeout) {
  return check_equivalence(configured_abc(), a, b, timeout);
}

}  // namespace aig::cec
