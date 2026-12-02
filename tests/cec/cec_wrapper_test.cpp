// Tests the CEC verdict logic against a fake ABC; does not need ABC.
#include <chrono>
#include <cstdlib>
#include <print>
#include <string>

#include "cec.hpp"

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::println(stderr, "FAIL: {}", what);
    ++failures;
  }
}

aig::cec::Verdict run_fake(const char* mode, std::chrono::milliseconds timeout = std::chrono::seconds(20)) {
  ::setenv("FAKE_ABC_MODE", mode, 1);
  auto r = aig::cec::check_equivalence(FAKE_ABC, "a.aig", "b.aig", timeout);
  std::println("{}: {} ({})", mode, aig::cec::to_string(r.verdict), r.detail);
  return r.verdict;
}

}  // namespace

int main() {
  using aig::cec::Verdict;
  using aig::cec::classify_output;

  expect(classify_output("Networks are equivalent.\n") == Verdict::equivalent, "plain line");
  expect(classify_output("x\nNetworks are equivalent after structural hashing.\n") == Verdict::equivalent,
         "later line");
  expect(classify_output(" Networks are equivalent\n") == Verdict::undecided, "leading space");
  expect(classify_output("Networks are equivalent: Cannot open file\n") == Verdict::undecided,
         "file name with the phrase as prefix");
  expect(classify_output("Networks are equivalent") == Verdict::equivalent, "no trailing newline");
  expect(classify_output("Cannot open input file \"Networks are equivalent.aig\".\n") == Verdict::undecided,
         "file name in read error");
  expect(classify_output("======== ABC command line \"cec -n \"Networks are equivalent.aig\" b\"\n") ==
             Verdict::undecided,
         "command echo");
  expect(classify_output("Networks are NOT EQUIVALENT.\n") == Verdict::not_equivalent, "not equivalent");
  expect(classify_output("") == Verdict::undecided, "empty");
  expect(classify_output("Networks are equivalent\r\n") == Verdict::equivalent, "CRLF line ending");
  expect(classify_output("Networks are NOT EQUIVALENT: cannot open\n") == Verdict::undecided,
         "NOT EQUIVALENT needs the same boundary");

  expect(run_fake("equivalent") == Verdict::equivalent, "fake equivalent");
  expect(run_fake("echo_only") == Verdict::undecided, "fake echo only");
  expect(run_fake("stderr_only") == Verdict::undecided, "verdict only on stderr");
  expect(run_fake("different") == Verdict::not_equivalent, "fake different");
  expect(run_fake("nonzero") == Verdict::abc_failed, "fake nonzero exit");
  expect(run_fake("crash") == Verdict::abc_failed, "fake crash");
  expect(run_fake("hang", std::chrono::milliseconds(300)) == Verdict::timeout, "fake timeout");
  expect(run_fake("close_then_hang", std::chrono::milliseconds(300)) == Verdict::timeout,
         "output closed but child still running");

  auto missing = aig::cec::check_equivalence("/nonexistent/abc", "a.aig", "b.aig");
  expect(missing.verdict == Verdict::abc_missing && !missing.passed(), "missing ABC fails");
  auto unset = aig::cec::check_equivalence(std::string(), "a.aig", "b.aig");
  expect(unset.verdict == Verdict::abc_missing && !unset.passed(), "unset ABC fails");
  ::setenv("FAKE_ABC_MODE", "equivalent", 1);
  auto quote = aig::cec::check_equivalence(FAKE_ABC, "a\".aig", "b.aig");
  expect(quote.verdict == Verdict::bad_argument && !quote.passed(), "quote in path rejected");

  if (failures == 0) std::println("cec wrapper ok");
  return failures == 0 ? 0 : 1;
}
