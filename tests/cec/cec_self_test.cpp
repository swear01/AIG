// Spec self-tests of the CEC wrapper against the real ABC (ABC_EXECUTABLE).
// A missing ABC makes this test fail, not skip.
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
    std::println(stderr, "FAIL: ABC_EXECUTABLE not found; CEC tests cannot run");
    return 1;
  }
  const std::filesystem::path dir = AIG_CEC_FIXTURES;
  check(Verdict::equivalent, dir / "and_or.aig", dir / "and_or.aig", "identical");
  check(Verdict::equivalent, dir / "and_or_symbols.aig", dir / "and_or.aig", "symbols removed");
  check(Verdict::not_equivalent, dir / "and_or.aig", dir / "and_or_swapped.aig",
        "two different POs swapped");

  const std::filesystem::path tricky = "Networks are equivalent.aig";
  if (std::filesystem::exists(tricky)) {
    std::println(stderr, "FAIL: '{}' unexpectedly exists in the working directory", tricky.string());
    return 1;
  }
  check(Verdict::undecided, tricky, dir / "and_or.aig",
        "missing file named 'Networks are equivalent.aig'");
  check(Verdict::undecided, dir / "and_or.aig", tricky, "missing file as second argument");

  if (failures == 0) std::println("cec self-test ok");
  return failures == 0 ? 0 : 1;
}
