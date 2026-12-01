#pragma once
// Combinational equivalence check through an external ABC:
//   ${ABC_EXECUTABLE} -c 'cec -n "<a>" "<b>"'
// ABC exits 0 even on read errors and non-equivalence, so the only passing
// outcome is a whole output line that starts with "Networks are equivalent".
// Timeouts, undecided results, read errors and a missing ABC all fail.

#include <chrono>
#include <filesystem>
#include <string>

namespace aig::cec {

enum class Verdict {
  equivalent,
  not_equivalent,  // ABC printed a non-equivalence line
  undecided,       // ABC finished without a verdict (read error, resource limit, ...)
  timeout,
  abc_missing,     // ABC executable not configured or not runnable
  abc_failed,      // non-zero exit or killed by a signal
  bad_argument,    // path cannot be passed safely to ABC
};

struct CecResult {
  Verdict verdict = Verdict::undecided;
  std::string output;  // ABC stdout + stderr, for diagnostics
  std::string detail;

  bool passed() const { return verdict == Verdict::equivalent; }
};

const char* to_string(Verdict v);

// The ABC path configured at build time (ABC_EXECUTABLE), possibly empty.
std::string configured_abc();

// Classifies ABC output: equivalent only if some whole line begins with
// "Networks are equivalent".
Verdict classify_output(const std::string& output);

CecResult check_equivalence(const std::string& abc, const std::filesystem::path& a,
                            const std::filesystem::path& b,
                            std::chrono::milliseconds timeout = std::chrono::seconds(120));

// Same, using configured_abc().
CecResult check_equivalence(const std::filesystem::path& a, const std::filesystem::path& b,
                            std::chrono::milliseconds timeout = std::chrono::seconds(120));

}  // namespace aig::cec
