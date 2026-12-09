// Command loop behaviour with a scripted engine: markers, comments, blank
// lines, batch stop-on-error, interactive exit status and the EOF flush.
#include <expected>
#include <filesystem>
#include <print>
#include <sstream>
#include <string>
#include <vector>

#include "command_loop.hpp"

namespace {

using aig::cli::Result;

struct FakeEngine final : aig::cli::Engine {
  std::vector<std::string> calls;
  bool fail_read = false;
  bool fail_finish = false;

  Result<> read(const std::filesystem::path& p) override {
    calls.push_back("read " + p.string());
    if (fail_read) return std::unexpected(std::string("cannot parse\nsecond line"));
    return {};
  }
  Result<> rewrite(const aig::cli::RewriteOptions& o) override {
    calls.push_back("rewrite " + (o.max_depth ? std::to_string(*o.max_depth) : "-") +
                    (o.rounds == 1 ? "" : " r" + std::to_string(o.rounds)) + (o.zero_gain ? " z" : ""));
    return {};
  }
  Result<> balance(const aig::cli::BalanceOptions& o) override {
    calls.push_back("balance " + (o.max_depth ? std::to_string(*o.max_depth) : "-"));
    return {};
  }
  Result<> refactor(const aig::cli::RefactorOptions& o) override {
    calls.push_back("refactor " + (o.max_depth ? std::to_string(*o.max_depth) : "-") +
                    (o.zero_gain ? " z" : ""));
    return {};
  }
  Result<> resub(const aig::cli::ResubOptions& o) override {
    calls.push_back("resub " + (o.max_depth ? std::to_string(*o.max_depth) : "-") + " " +
                    std::to_string(o.max_leaves) + " " + std::to_string(o.max_new_nodes));
    return {};
  }
  Result<> fraig(const aig::cli::FraigOptions& o, std::string* report) override {
    calls.push_back("fraig " + (o.max_depth ? std::to_string(*o.max_depth) : "-") + " " +
                    std::to_string(o.max_leaves) + " " + std::to_string(o.max_window) + " " +
                    std::to_string(o.words) + " " + std::to_string(o.rounds));
    if (report) *report = "fraig: round=1\n";
    return {};
  }
  Result<> sop_balance(const aig::cli::SopBalanceOptions& o, std::string* report) override {
    calls.push_back("sopbalance " + (o.max_depth ? std::to_string(*o.max_depth) : "-") + " " +
                    std::to_string(o.relax) + " " + std::to_string(o.rounds));
    if (report) *report = "sopbalance: round=1\n";
    return {};
  }
  Result<> rewrite_pair(const aig::cli::RewritePairOptions& o) override {
    calls.push_back("rewrite_pair " + (o.max_depth ? std::to_string(*o.max_depth) : "-") + " " +
                    (o.max_candidates ? std::to_string(*o.max_candidates) : "-"));
    return {};
  }
  Result<> run() override {
    calls.push_back("run");
    return {};
  }
  Result<aig::cli::Stats> stats() override {
    calls.push_back("stats");
    return aig::cli::Stats{.ands = 7, .depth = 3, .pis = 2, .pos = 1};
  }
  Result<> write(const std::filesystem::path& p) override {
    calls.push_back("write " + p.string());
    return {};
  }
  Result<> finish() override {
    calls.push_back("finish");
    if (fail_finish) return std::unexpected(std::string("commit failed"));
    return {};
  }
};

int failures = 0;

template <class A, class B>
void expect_eq(const A& got, const B& want, const char* what) {
  if (!(got == want)) {
    std::println(stderr, "FAIL: {}\n--- got ---\n{}\n--- want ---\n{}", what, got, want);
    ++failures;
  }
}

struct Run {
  int status;
  std::string out;
  std::string err;
  std::vector<std::string> calls;
};

Run run(const std::string& script, aig::cli::Mode mode, FakeEngine engine = {}, bool prompt = false) {
  std::istringstream in(script);
  std::ostringstream out, err;
  int status = aig::cli::run_command_loop(engine, in, out, err, {.mode = mode, .prompt = prompt});
  return {status, out.str(), err.str(), engine.calls};
}

std::string join(const std::vector<std::string>& v) {
  std::string s;
  for (const auto& x : v) s += x + ";";
  return s;
}

}  // namespace

int main() {
  using aig::cli::Mode;

  // Comments and blank lines produce no marker; output precedes the marker.
  {
    auto r = run("# header\n\n   \n  # indented comment\nread in.aig\nstats\r\nrewrite --max-depth 5\nrewrite --rounds 0\nrewrite -z\n"
                 "rewrite_pair --max-candidates 10\nrun\nwrite \"out dir/o.aig\"\n",
                 Mode::batch);
    expect_eq(r.status, 0, "batch success status");
    expect_eq(r.out, std::string("ok\nands=7 depth=3 pis=2 pos=1\nok\nok\nok\nok\nok\nok\nok\n"), "batch markers");
    expect_eq(join(r.calls),
              std::string("read in.aig;stats;rewrite 5;rewrite - r0;rewrite - z;rewrite_pair - 10;run;write out dir/o.aig;finish;"),
              "batch calls");
    expect_eq(r.err, std::string(), "no prompt without a terminal");
  }
  {
    auto r = run("resyn2rs --max-depth 7\n", Mode::batch);
    expect_eq(r.status, 0, "resyn2rs command succeeds");
    expect_eq(r.out, std::string("ok\n"), "resyn2rs sends one marker");
    expect_eq(join(r.calls),
              std::string("balance 7;resub 7 6 1;rewrite 7;resub 7 6 2;refactor 7;resub 7 8 1;"
                          "balance 7;resub 7 8 2;rewrite 7;resub 7 10 1;rewrite 7 z;resub 7 10 2;"
                          "balance 7;resub 7 12 1;refactor 7 z;resub 7 12 2;rewrite 7 z;"
                          "balance 7;finish;"),
              "resyn2rs forwards its depth bound to every step");
  }
  {
    auto r = run("fraig\nfraig -K 8 -N 32 -W 4 --rounds 0 --max-depth 9 -v\n", Mode::batch);
    expect_eq(r.status, 0, "fraig command succeeds");
    expect_eq(r.out, std::string("ok\nfraig: round=1\nok\n"), "fraig -v prints the report before the marker");
    expect_eq(join(r.calls), std::string("fraig - 16 256 64 1;fraig 9 8 32 4 0;finish;"),
              "fraig forwards its options");
    for (const char* bad : {"fraig -K 1\n", "fraig -K 17\n", "fraig -N 0\n", "fraig -N 1025\n",
                            "fraig -W 0\n", "fraig -W 4097\n"}) {
      auto rejected = run(bad, Mode::batch);
      expect_eq(rejected.status, 1, bad);
      expect_eq(join(rejected.calls), std::string(), "a rejected fraig option reaches no engine");
    }
  }
  {
    auto r = run("rewrite -d\nrewrite -d --relax 2 --rounds 0 --max-depth 9 -v\n", Mode::batch);
    expect_eq(r.status, 0, "rewrite -d succeeds");
    expect_eq(r.out, std::string("ok\nsopbalance: round=1\nok\n"),
              "rewrite -d -v prints the report before the marker");
    expect_eq(join(r.calls), std::string("sopbalance - 0 1;sopbalance 9 2 0;finish;"),
              "rewrite -d forwards its options to the depth pass");
    for (const auto* bad : {"rewrite -d --relax -1\n", "rewrite -d -z\n", "rewrite --relax 1\n",
                            "rewrite -v\n", "sopbalance\n"}) {
      auto rejected = run(bad, Mode::batch);
      expect_eq(rejected.status, 1, (std::string("rejected: ") + bad).c_str());
      expect_eq(join(rejected.calls), std::string(), (std::string("no engine call: ") + bad).c_str());
    }
  }
  // Batch: the first error stops the script, exit non-zero, no EOF flush.
  {
    auto r = run("run\nbogus\nrun\n", Mode::batch);
    expect_eq(r.status, 1, "batch error status");
    expect_eq(r.out, std::string("ok\nerror: unknown command 'bogus'\n"), "batch stops at error");
    expect_eq(join(r.calls), std::string("run;"), "batch skips rest");
  }
  // Interactive: errors are reported and the loop continues; EOF exits 1.
  {
    FakeEngine e;
    e.fail_read = true;
    auto r = run("read x.aig\nrun\nrewrite --max-depth -1\nrewrite --bogus\nstats extra\nread\nrun\n",
                 Mode::interactive, e);
    expect_eq(r.status, 1, "interactive status after error");
    std::istringstream lines(r.out);
    std::string line;
    std::vector<std::string> got;
    while (std::getline(lines, line)) got.push_back(line);
    expect_eq(got.size(), std::size_t{7}, "one marker per command");
    if (got.size() < 7) got.resize(7);  // keep the checks below safe when the count is wrong
    expect_eq(got.at(0), std::string("error: cannot parse second line"), "multi-line message folded");
    expect_eq(got.at(1), std::string("ok"), "continues after error");
    for (std::size_t i : {2u, 3u, 4u, 5u}) {
      expect_eq(got.at(i).starts_with("error: "), true, "argument errors reported");
    }
    expect_eq(got.at(6), std::string("ok"), "last command ok");
    expect_eq(join(r.calls), std::string("read x.aig;run;run;finish;"), "bad arguments never reach engine");
  }
  // Interactive success exits 0; prompt only when requested, on err.
  {
    auto r = run("run\n", Mode::interactive, {}, true);
    expect_eq(r.status, 0, "interactive success status");
    expect_eq(r.out, std::string("ok\n"), "prompt not on stdout");
    expect_eq(r.err.starts_with("aig> "), true, "prompt on stderr");
  }
  // EOF flush failure: error on stderr, no extra marker, non-zero exit.
  {
    FakeEngine e;
    e.fail_finish = true;
    auto r = run("run", Mode::interactive, e);  // last line without newline
    expect_eq(r.status, 1, "finish failure status");
    expect_eq(r.out, std::string("ok\n"), "no marker for EOF flush");
    expect_eq(r.err.find("commit failed") != std::string::npos, true, "finish error on stderr");
  }
  // Empty input: no markers, success.
  {
    auto r = run("", Mode::interactive);
    expect_eq(r.status, 0, "empty input status");
    expect_eq(r.out, std::string(), "empty input output");
  }
  // Help prints before ok and does not call the engine.
  {
    auto r = run("rewrite_pair --help\n", Mode::batch);
    expect_eq(r.status, 0, "help status");
    expect_eq(r.out.ends_with("\nok\n"), true, "help then ok");
    expect_eq(join(r.calls), std::string("finish;"), "help does not run");
  }
  // Tokenizer.
  {
    auto t = aig::cli::tokenize("  write  \"a b\"c  x ");
    expect_eq(t.has_value() && *t == std::vector<std::string>{"write", "a bc", "x"}, true, "tokenize");
    expect_eq(aig::cli::tokenize("read \"x").has_value(), false, "unterminated quote");
    auto r = run("read \"x\n", Mode::batch);
    expect_eq(r.out, std::string("error: unterminated quote\n"), "quote error marker");
  }

  if (failures == 0) std::println("command loop ok");
  return failures == 0 ? 0 : 1;
}
