#pragma once
// Combinational equivalence check through an external ABC:
//   abc -c 'cec -n "<a>" "<b>"'
// ABC is optional: it is $AIG_ABC if set, else `abc` on PATH. Tests that need it skip
// (exit kSkipNoAbc) when neither exists. ABC exits 0 even on read errors and
// non-equivalence, so the only passing outcome is a whole output line that starts with
// "Networks are equivalent". Timeouts, undecided results and read errors fail.

#include <chrono>
#include <filesystem>
#include <string>

#include "run/abc.hpp"

namespace aig::cec {

struct CecResult {
  Verdict verdict = Verdict::undecided;
  std::string output;  // ABC stdout + stderr, for diagnostics
  std::string detail;

  bool passed() const { return verdict == Verdict::equivalent; }
};

const char* to_string(Verdict v);

// ctest SKIP_RETURN_CODE of the tests that need ABC.
inline constexpr int kSkipNoAbc = 77;

CecResult check_equivalence(const std::string& abc, const std::filesystem::path& a,
                            const std::filesystem::path& b,
                            std::chrono::milliseconds timeout = std::chrono::seconds(120));

// Same, using configured_abc().
CecResult check_equivalence(const std::filesystem::path& a, const std::filesystem::path& b,
                            std::chrono::milliseconds timeout = std::chrono::seconds(120));

}  // namespace aig::cec
