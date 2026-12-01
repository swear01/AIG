// Spec self-tests of the CEC wrapper against the real ABC (ABC_EXECUTABLE).
// A missing ABC makes this test fail, not skip.
#include <filesystem>
#include <print>

#include "cec.hpp"

namespace {

int failures = 0;

void check(bool want_pass, const std::filesystem::path& a, const std::filesystem::path& b,
           const char* what) {
  auto r = aig::cec::check_equivalence(a, b);
  std::println("{}: {} {}", what, aig::cec::to_string(r.verdict), r.detail);
  if (r.passed() != want_pass) {
    std::println(stderr, "FAIL: {} (expected {})\n{}", what, want_pass ? "pass" : "fail", r.output);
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
  check(true, dir / "and_or.aig", dir / "and_or.aig", "identical");
  check(true, dir / "and_or_symbols.aig", dir / "and_or.aig", "symbols removed");
  check(false, dir / "and_or.aig", dir / "and_or_swapped.aig", "two different POs swapped");

  const std::filesystem::path tricky = "Networks are equivalent.aig";
  if (std::filesystem::exists(tricky)) {
    std::println(stderr, "FAIL: '{}' unexpectedly exists in the working directory", tricky.string());
    return 1;
  }
  check(false, tricky, dir / "and_or.aig", "missing file named 'Networks are equivalent.aig'");
  check(false, dir / "and_or.aig", tricky, "missing file as second argument");

  if (failures == 0) std::println("cec self-test ok");
  return failures == 0 ? 0 : 1;
}
