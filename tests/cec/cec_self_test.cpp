// Spec self-tests of the CEC wrapper against the real ABC (AIG_ABC or abc on PATH).
// Without ABC the test exits with kSkipNoAbc and ctest reports it as skipped.
#include <filesystem>
#include <print>

#include "cec.hpp"

namespace {

using aig::cec::Verdict;

int failures = 0;

// Each case names the exact verdict it expects, so a timeout or a missing ABC
// cannot pass as "not equivalent".
void check(Verdict want, const std::filesystem::path& a, const std::filesystem::path& b,
           const char* what) {
  auto r = aig::cec::check_equivalence(a, b);
  std::println("{}: {} {}", what, aig::cec::to_string(r.verdict), r.detail);
  if (r.verdict != want) {
    std::println(stderr, "FAIL: {} (expected {}, got {})\n{}", what, aig::cec::to_string(want),
                 aig::cec::to_string(r.verdict), r.output);
    ++failures;
  }
}

}  // namespace

int main() {
  if (aig::cec::configured_abc().empty()) {
    std::println("skipped: no ABC (set AIG_ABC or put abc on PATH)");
    return aig::cec::kSkipNoAbc;
  }
  const std::filesystem::path dir = AIG_CEC_FIXTURES;
  check(Verdict::equivalent, dir / "and_or.aig", dir / "and_or.aig", "identical");
  check(Verdict::equivalent, dir / "and_or_symbols.aig", dir / "and_or.aig", "symbols removed");
  check(Verdict::not_equivalent, dir / "and_or.aig", dir / "and_or_swapped.aig",
        "two different POs swapped");

  const std::filesystem::path tricky = "Networks are equivalent.aig";
  std::error_code ec;
  if (std::filesystem::exists(tricky, ec) || ec) {
    std::println(stderr, "FAIL: '{}' exists or cannot be checked in the working directory", tricky.string());
    ++failures;
  } else {
    check(Verdict::undecided, tricky, dir / "and_or.aig",
          "missing file named 'Networks are equivalent.aig'");
    check(Verdict::undecided, dir / "and_or.aig", tricky, "missing file as second argument");
  }

  if (failures == 0) std::println("cec self-test ok");
  return failures == 0 ? 0 : 1;
}
