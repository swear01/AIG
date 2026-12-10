// Tests the CEC verdict logic against a fake ABC; does not need ABC.
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <print>
#include <string>
#include <unistd.h>
#include <utility>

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

// Restores an environment variable on scope exit.
struct EnvGuard {
  std::string name;
  std::optional<std::string> value;
  explicit EnvGuard(std::string n) : name(std::move(n)) {
    if (const char* v = std::getenv(name.c_str())) value = v;
  }
  EnvGuard(const EnvGuard&) = delete;
  EnvGuard& operator=(const EnvGuard&) = delete;
  ~EnvGuard() {
    if (value) ::setenv(name.c_str(), value->c_str(), 1);
    else ::unsetenv(name.c_str());
  }
};

// configured_abc(): AIG_ABC wins, then the first executable regular `abc` on PATH.
void check_configured_abc() {
  namespace fs = std::filesystem;
  std::string pattern = (fs::current_path() / "cec_wrapper_path.XXXXXX").string();
  if (::mkdtemp(pattern.data()) == nullptr) return expect(false, "mkdtemp");
  const fs::path root(pattern);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() { std::error_code ignored; fs::remove_all(dir, ignored); }
  } cleanup{root};
  const EnvGuard abc_env("AIG_ABC"), path_env("PATH");
  const auto make = [&](const char* dir, fs::perms perms) {
    std::error_code ec;
    fs::create_directories(root / dir, ec);
    if (ec) return false;
    std::ofstream out(root / dir / "abc");
    out << "#!/bin/sh\n";
    out.close();
    if (!out) return false;
    fs::permissions(root / dir / "abc", perms, ec);
    return !ec;
  };
  std::error_code ec;
  const bool ready = make("plain", fs::perms::owner_read | fs::perms::owner_write) &&
                     make("exec", fs::perms::owner_all) &&
                     fs::create_directories(root / "dir" / "abc", ec);  // a directory named abc is skipped
  if (!ready) return expect(false, "create PATH fixtures");
  const auto exec = (root / "exec" / "abc").string();
  const auto path = ":" + (root / "plain").string() + ":" + (root / "dir").string() + "::" +
                    (root / "exec").string();
  ::unsetenv("AIG_ABC");
  ::setenv("PATH", path.c_str(), 1);
  expect(aig::cec::configured_abc() == exec, "PATH skips empty, non-executable and directory");
  ::setenv("AIG_ABC", "/explicit/abc", 1);
  expect(aig::cec::configured_abc() == "/explicit/abc", "AIG_ABC wins over PATH");
  ::setenv("AIG_ABC", "", 1);
  expect(aig::cec::configured_abc() == exec, "empty AIG_ABC falls back to PATH");
  ::setenv("PATH", (root / "plain").string().c_str(), 1);
  expect(aig::cec::configured_abc().empty(), "no executable abc");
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

  check_configured_abc();

  if (failures == 0) std::println("cec wrapper ok");
  return failures == 0 ? 0 : 1;
}
