// Command loop behaviour with a scripted engine: markers, comments, blank
// lines, batch stop-on-error, interactive exit status and the EOF flush.
#include <expected>
#include <filesystem>
#include <print>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <chrono>
#include <vector>

#include "command_loop.hpp"

namespace {

using aig::cli::Result;

struct FakeEngine final : aig::cli::Engine {
  std::vector<std::string> calls;
  bool fail_read = false;
  bool fail_finish = false;
  // Depth reported by stats; each pass lowers it by `shrink` (a pass that removes levels).
  std::uint64_t depth = 3;
  std::vector<std::uint64_t> and_counts;
  std::size_t stats_calls = 0, fail_stats = 0;
  std::uint64_t shrink = 0;
  int resubs = 0, fail_resub = 0;  // the resub call that fails, counting from 1; 0 = none
  void pass_done() { depth = depth > shrink ? depth - shrink : 0; }

  Result<> read(const std::filesystem::path& p) override {
    calls.push_back("read " + p.string());
    if (fail_read) return std::unexpected(std::string("cannot parse\nsecond line"));
    return {};
  }
  Result<> rewrite(const aig::cli::RewriteOptions& o) override {
    calls.push_back("rewrite " + (o.max_depth ? std::to_string(*o.max_depth) : "-") +
                    (o.rounds == 1 ? "" : " r" + std::to_string(o.rounds)) + (o.zero_gain ? " z" : ""));
    pass_done();
    return {};
  }
  Result<> balance(const aig::cli::BalanceOptions& o) override {
    calls.push_back("balance " + (o.max_depth ? std::to_string(*o.max_depth) : "-"));
    pass_done();
    return {};
  }
  Result<> refactor(const aig::cli::RefactorOptions& o) override {
    calls.push_back("refactor " + (o.max_depth ? std::to_string(*o.max_depth) : "-") +
                    (o.zero_gain ? " z" : ""));
    pass_done();
    return {};
  }
  Result<> resub(const aig::cli::ResubOptions& o) override {
    calls.push_back("resub " + (o.max_depth ? std::to_string(*o.max_depth) : "-") + " " +
                    std::to_string(o.max_leaves) + " " + std::to_string(o.max_new_nodes) +
                    (o.odc_levels ? " F" + std::to_string(o.odc_levels) : "") +
                    (o.preserve_levels ? " l" : "") + (o.zero_gain ? " z" : ""));
    if (++resubs == fail_resub) return std::unexpected(std::string("resub failed"));
    pass_done();
    return {};
  }
  Result<> fraig(const aig::cli::FraigOptions& o, std::string* report) override {
    calls.push_back("fraig " + (o.max_depth ? std::to_string(*o.max_depth) : "-") + " " +
                    std::to_string(o.max_leaves) + " " + std::to_string(o.max_window) + " " +
                    std::to_string(o.words) + " " + std::to_string(o.rounds) +
                    (o.conflicts != 100000 ? " C" + std::to_string(o.conflicts) : ""));
    if (report) *report = "fraig: round=1\n";
    return {};
  }
  Result<> sop_balance(const aig::cli::SopBalanceOptions& o, std::string* report) override {
    calls.push_back((o.area ? "cover " : "sopbalance ") +
                    (o.max_depth ? std::to_string(*o.max_depth) : "-") + " " +
                    std::to_string(o.relax) + " " + std::to_string(o.rounds) +
                    (o.leaves != 4 ? " K" + std::to_string(o.leaves) : "") +
                    (o.cuts != 8 ? " C" + std::to_string(o.cuts) : ""));
    if (report) *report = o.area ? "cover: ands=1->1\n" : "rewrite -d: round=1\n";
    return {};
  }
  Result<> rewrite_pair(const aig::cli::RewritePairOptions& o) override {
    calls.push_back("rewrite_pair " + (o.max_depth ? std::to_string(*o.max_depth) : "-") + " " +
                    (o.max_candidates ? std::to_string(*o.max_candidates) : "-"));
    return {};
  }
  Result<> checkpoint(const std::string& name) override {
    calls.push_back("checkpoint " + name);
    return {};
  }
  Result<> restore(const std::string& name) override {
    calls.push_back("restore " + name);
    if (name == "missing") return std::unexpected("no checkpoint named 'missing'");
    return {};
  }
  Result<> discard(const std::string& name) override {
    calls.push_back("discard " + name);
    return {};
  }
  Result<aig::cli::CheckpointList> checkpoints() override {
    calls.push_back("checkpoints");
    return aig::cli::CheckpointList{
        .lines = {{.name = "a", .ands = 7, .depth = 3, .bytes = 0, .storage = "live"},
                  {.name = "b", .ands = 9, .depth = 4, .bytes = 24, .storage = "delta"}},
        .total_bytes = 24,
        .graph_bytes = 88};
  }
  int run_sleep_ms = 0;
  Result<> run() override {
    calls.push_back("run");
    std::this_thread::sleep_for(std::chrono::milliseconds(run_sleep_ms));
    return {};
  }
  Result<aig::cli::Stats> stats() override {
    calls.push_back("stats");
    const auto ands = stats_calls < and_counts.size() ? and_counts[stats_calls] : 7;
    if (++stats_calls == fail_stats) return std::unexpected("stats failed");
    return aig::cli::Stats{.ands = ands, .depth = depth, .pis = 2, .pos = 1};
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

// `stats` ends with the wall time of the previous command, which varies between runs.
std::string strip_last_ms(std::string text) {
  return std::regex_replace(text, std::regex(" last_ms=[0-9]+\\.[0-9]{3}"), "");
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
  return {status, strip_last_ms(out.str()), err.str(), engine.calls};
}

std::string join(const std::vector<std::string>& v) {
  std::string s;
  for (const auto& x : v) s += x + ";";
  return s;
}

}  // namespace

int main() {
  using aig::cli::Mode;

  // The hook runs before every read, including the one that finds the end.
  {
    FakeEngine engine;
    std::istringstream in("read in.aig\nstats\n");
    std::ostringstream out, err;
    std::vector<std::size_t> calls;
    aig::cli::run_command_loop(engine, in, out, err,
                               {.before_read = [&] { calls.push_back(engine.calls.size()); }});
    expect_eq(calls.size(), std::size_t{3}, "hook runs before each read");
    expect_eq(calls.front(), std::size_t{0}, "hook runs before the first command");
  }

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
  // With a fixed depth only the three gain measurements need stats.
  const auto bounded_resyn2rs = [](bool widen) {
    const std::string f = widen ? " F3;" : " F2;";
    return "balance 7;stats;resub 7 6 2 F2;stats;rewrite 7;stats;refactor 7;balance 7;"
           "resub 7 8 2" + f + "rewrite 7 z;resub 7 10 2" + f +
           "balance 7;refactor 7 z;resub 7 12 2" + f + "rewrite 7 z;balance 7;";
  };
  // A tie or a larger rewrite gain keeps F=2. Only a larger resub gain widens the search.
  for (const auto after_rewrite : {59u, 60u, 61u}) {
    FakeEngine engine;
    engine.and_counts = {100, 80, after_rewrite};
    auto r = run("resyn2rs --max-depth 7\n", Mode::batch, engine);
    expect_eq(r.status, 0, "resyn2rs command succeeds");
    expect_eq(r.out, std::string("ok\n"), "resyn2rs sends one marker");
    expect_eq(join(r.calls), bounded_resyn2rs(after_rewrite > 60) + "finish;",
              "resyn2rs chooses the remaining ODC levels from the first two gains");
  }
  // The resyn2rs steps as the fake engine records them, before adding the ODC levels.
  const std::vector<std::string> resyn2rs_steps = {
      "balance D", "resub D 6 2", "rewrite D", "refactor D", "balance D", "resub D 8 2",
      "rewrite D z", "resub D 10 2", "balance D", "refactor D z", "resub D 12 2",
      "rewrite D z", "balance D"};
  const auto bound = [](std::string step, std::uint64_t depth, unsigned levels) {
    step.replace(step.find('D'), 1, std::to_string(depth));
    if (step.starts_with("resub") && levels) step += " F" + std::to_string(levels);
    return step;
  };
  for (const auto levels : {0u, 9u}) {
    auto r = run("resyn2rs -F " + std::to_string(levels) + " --max-depth 7\n", Mode::batch);
    std::string expected;
    for (const auto& step : resyn2rs_steps) expected += bound(step, 7, levels) + ";";
    expect_eq(join(r.calls), expected + "finish;", "explicit -F fixes every resub without stats");
  }
  {
    FakeEngine engine;
    engine.depth = 20;
    engine.shrink = 1;
    engine.and_counts = {105, 100, 80, 75};
    auto r = run("resyn2rs\n", Mode::batch, engine);
    expect_eq(join(r.calls), std::string(
        "stats;balance 20;stats;resub 19 6 2 F2;stats;rewrite 18;stats;refactor 17;"
        "stats;balance 16;stats;resub 15 8 2 F3;stats;rewrite 14 z;stats;resub 13 10 2 F3;"
        "stats;balance 12;stats;refactor 11 z;stats;resub 10 12 2 F3;stats;rewrite 9 z;"
        "stats;balance 8;finish;"), "resyn2rs reuses each step's depth snapshot");
  }
  {
    FakeEngine engine;
    engine.fail_resub = 2;
    auto r = run("resyn2rs -F 0 --max-depth 9\n", Mode::batch, engine);
    expect_eq(join(r.calls), std::string("balance 9;resub 9 6 2;rewrite 9;refactor 9;balance 9;"
                                         "resub 9 8 2;"), "explicit F0 disables adaptation");
    expect_eq(r.out, std::string("committed balance --max-depth 9\n"
                                 "committed resub -K 6 -N 2 -F 0 --max-depth 9\n"
                                 "committed rewrite --max-depth 9\n"
                                 "committed refactor --max-depth 9\n"
                                 "committed balance --max-depth 9\nerror: resub failed\n"),
              "resyn2rs reports the actual completed commands");
    engine.fail_stats = 1;
    auto interrupted = run("resyn2rs --max-depth 9\n", Mode::batch, engine);
    expect_eq(interrupted.out, std::string("committed balance --max-depth 9\n"
                                           "error: stats failed\n"),
              "a stats failure preserves the committed prefix");
  }
  {
    // Replay a prefix that includes the adaptive switch to F=3.
    FakeEngine engine;
    engine.and_counts = {100, 80, 75};
    engine.fail_resub = 3;
    auto r = run("resyn2rs --max-depth 7\n", Mode::batch, engine);
    expect_eq(r.status, 1, "resyn2rs fails with its step");
    expect_eq(r.out, std::string("committed balance --max-depth 7\n"
                                 "committed resub -K 6 -N 2 -F 2 --max-depth 7\n"
                                 "committed rewrite --max-depth 7\n"
                                 "committed refactor --max-depth 7\n"
                                 "committed balance --max-depth 7\n"
                                 "committed resub -K 8 -N 2 -F 3 --max-depth 7\n"
                                 "committed rewrite -z --max-depth 7\n"
                                 "error: resub failed\n"),
              "resyn2rs lists the committed prefix with the selected levels");
    std::istringstream lines(r.out);
    std::string script;
    for (std::string line; std::getline(lines, line) && line.starts_with("committed ");)
      script += line.substr(10) + "\n";
    auto replay = run(script, Mode::batch);
    expect_eq(join(replay.calls), std::string("balance 7;resub 7 6 2 F2;rewrite 7;refactor 7;"
                                              "balance 7;resub 7 8 2 F3;rewrite 7 z;finish;"),
              "the committed lines replay the same steps");
  }
  {
    auto r = run("resub -K 10 -N 2 -F 3 -l -z --max-depth 9\nresub --zero-gain\n"
                 "fraig -C 500\nfraig -C 0\nrewrite --zero-gain\nrewrite --depth\n",
                 Mode::batch);
    expect_eq(r.status, 0, "options succeed");
    expect_eq(join(r.calls),
              std::string("resub 9 10 2 F3 l z;resub - 8 1 z;fraig - 16 256 64 0 C500;"
                          "fraig - 16 256 64 0 C0;rewrite - z;sopbalance - 0 1;finish;"),
              "resub, fraig and long rewrite options reach the engine");
    for (const char* bad : {"resub -F 10\n", "resub -K 3\n", "resub -N 3\n", "fraig -C -1\n",
                            "write\n", "write a b\n", "run x\n", "read\n", "read a b\n",
                            "resyn2rs -F 10\n", "resyn2rs --compact\n",
                            "refactor -N 1\n", "refactor -N 13\n"}) {
      auto rejected = run(bad, Mode::batch);
      expect_eq(rejected.status, 1, bad);
      expect_eq(rejected.out.starts_with("error: "), true, bad);
      expect_eq(join(rejected.calls), std::string(), bad);
    }
  }
  {
    // A named flow runs its steps in order and adds its depth bound to every step.
    auto r = run("cleanrs --max-depth 7\n", Mode::batch);
    expect_eq(r.status, 0, "named flow succeeds");
    expect_eq(r.out, std::string("ok\n"), "named flow sends one marker");
    expect_eq(join(r.calls), bounded_resyn2rs(false) + "refactor 7;rewrite 7 z;balance 7;finish;",
              "named flow forwards its depth bound to every step");
    // Without a bound every step keeps the depth it starts from; resyn2rs bounds its own passes.
    FakeEngine engine;
    engine.depth = 40;
    engine.shrink = 1;
    auto unbounded = run("cleanrs\n", Mode::batch, engine);
    expect_eq(unbounded.status, 0, "named flow without a bound succeeds");
    std::string expected;
    std::uint64_t depth = 40;
    for (const auto& step : resyn2rs_steps) expected += "stats;" + bound(step, depth--, 2) + ";";
    expected += "stats;refactor " + std::to_string(depth--) + ";";
    expected += "stats;rewrite " + std::to_string(depth--) + " z;";
    expected += "stats;balance " + std::to_string(depth--) + ";";
    expect_eq(join(unbounded.calls), expected + "finish;",
              "named flow bounds each step by the depth it starts from");
    // polish bounds every step by the depth the flow starts from.
    FakeEngine polish_engine;
    polish_engine.depth = 40;
    polish_engine.shrink = 1;
    auto polish = run("polish\n", Mode::batch, polish_engine);
    expect_eq(polish.status, 0, "polish succeeds");
    expected = "stats;";
    for (const auto& step : resyn2rs_steps)
      expected += bound(step, 40, 2) + ";";
    expect_eq(join(polish.calls),
              expected + "resub 40 12 2 F4;rewrite 40 z;refactor 40 z;resub 40 10 2 F2 z;finish;",
              "polish keeps the depth it starts from for every step");
    // Every flow's steps parse and run.
    for (const char* flow : {"kick3", "qualrs", "depthrs", "cleanrs", "polish"}) {
      auto all = run(std::string(flow) + " --max-depth 7\n", Mode::batch);
      expect_eq(all.status, 0, (std::string("flow runs: ") + flow).c_str());
      expect_eq(all.out, std::string("ok\n"), (std::string("flow marker: ") + flow).c_str());
    }
    auto help = run("cleanrs -h\n", Mode::batch);
    expect_eq(help.status, 0, "named flow help succeeds");
    expect_eq(help.out.find("Steps: resyn2rs; refactor; rewrite -z; balance") != std::string::npos,
              true, "named flow help lists its steps");
    // A failing step: the steps before it, and the passes its own resyn2rs finished, are listed.
    FakeEngine failing;
    failing.fail_resub = 5;  // the first resub of the second resyn2rs in qualrs (4 per resyn2rs)
    auto partial = run("qualrs --max-depth 7\n", Mode::batch, failing);
    expect_eq(partial.out, std::string("committed resyn2rs --max-depth 7\n"
                                       "committed fraig --max-depth 7\n"
                                       "committed rewrite -d --relax 1 --max-depth 7\n"
                                       "committed balance --max-depth 7\n"
                                       "error: qualrs: resyn2rs: resub failed\n"),
              "a named flow lists its committed steps, then those of the failed step");
    auto bad = run("cleanrs -z\n", Mode::batch);
    expect_eq(bad.status, 1, "named flow rejects other options");
    expect_eq(join(bad.calls), std::string(), "a rejected flow option reaches no engine");
  }
  {
    auto r = run("fraig\nfraig -K 8 -N 32 -W 4 --rounds 0 --max-depth 9 -v\n", Mode::batch);
    expect_eq(r.status, 0, "fraig command succeeds");
    expect_eq(r.out, std::string("ok\nfraig: round=1\nok\n"), "fraig -v prints the report before the marker");
    expect_eq(join(r.calls), std::string("fraig - 16 256 64 0;fraig 9 8 32 4 0;finish;"),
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
    expect_eq(r.out, std::string("ok\nrewrite -d: round=1\nok\n"),
              "rewrite -d -v prints the report before the marker");
    expect_eq(join(r.calls), std::string("sopbalance - 0 1;sopbalance 9 2 0;finish;"),
              "rewrite -d forwards its options to the depth pass");
    auto wide = run("rewrite -d -K 6 -C 12\nrewrite -d -K 5\n", Mode::batch);
    expect_eq(wide.status, 0, "rewrite -d -K succeeds");
    expect_eq(join(wide.calls), std::string("sopbalance - 0 1 K6 C12;sopbalance - 0 1 K5;finish;"),
              "rewrite -d forwards -K and -C");
    for (const auto* bad : {"rewrite -d -K 3\n", "rewrite -d -K 7\n", "rewrite -d -C 1\n",
                            "rewrite -d -C 17\n", "rewrite -K 6\n", "rewrite -C 8\n",
                            "rewrite -d --relax -1\n", "rewrite -d -z\n", "rewrite --relax 1\n",
                            "rewrite -v\n", "sopbalance\n"}) {
      auto rejected = run(bad, Mode::batch);
      expect_eq(rejected.status, 1, (std::string("rejected: ") + bad).c_str());
      expect_eq(join(rejected.calls), std::string(), (std::string("no engine call: ") + bad).c_str());
    }
  }
  {
    auto r = run("cover\ncover --max-depth 9 -v\n", Mode::batch);
    expect_eq(r.status, 0, "cover succeeds");
    expect_eq(r.out, std::string("ok\ncover: ands=1->1\nok\n"), "cover -v prints its report");
    expect_eq(join(r.calls), std::string("cover - 0 1;cover 9 0 1;finish;"),
              "cover forwards its depth limit");
    for (const auto* bad : {"cover --relax 1\n", "cover --rounds 2\n", "cover -z\n"}) {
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
  // Checkpoint commands parse one name; the list has one line per checkpoint and a total.
  {
    auto r = run("checkpoint a\ncheckpoint\nrestore b\nrestore missing\ndiscard a\ncheckpoints\n"
                 "checkpoint a b\n",
                 Mode::interactive);
    expect_eq(r.out, std::string("ok\n"
                                 "error: checkpoint: name is required\n"
                                 "ok\n"
                                 "error: no checkpoint named 'missing'\n"
                                 "ok\n"
                                 "checkpoint name=a ands=7 depth=3 bytes=0 storage=live\n"
                                 "checkpoint name=b ands=9 depth=4 bytes=24 storage=delta\n"
                                 "checkpoints count=2 bytes=24 graph_bytes=88\n"
                                 "ok\n"
                                 "error: checkpoint: checkpoint: The following argument was not expected: b\n"),
              "checkpoint markers");
    expect_eq(join(r.calls),
              std::string("checkpoint a;restore b;restore missing;discard a;checkpoints;finish;"),
              "checkpoint calls");
  }
  // Names are one token of the listing: letters, digits, '_', '-' and '.', not starting with
  // '-' (which would parse as an option).
  {
    auto r = run("checkpoint \"trial one\"\ncheckpoint a=b\nrestore \"x y\"\ndiscard \"\"\n"
                 "checkpoint -\ncheckpoint run-2.best_A\n",
                 Mode::interactive);
    std::istringstream lines(r.out);
    std::string line;
    int errors = 0;
    while (std::getline(lines, line)) errors += line.starts_with("error: ") &&
                                                line.find("invalid checkpoint name") != std::string::npos;
    expect_eq(errors, 5, "invalid names rejected");
    expect_eq(r.out.ends_with("\nok\n"), true, "a valid name is accepted");
    expect_eq(join(r.calls), std::string("checkpoint run-2.best_A;finish;"),
              "invalid names reach no engine");
    auto dash = run("checkpoint -\ncheckpoint -z\nrestore --x\n", Mode::interactive);
    expect_eq(std::regex_match(dash.out, std::regex("(error: [^\n]*\n){3}")), true,
              "names starting with '-' are rejected");
    expect_eq(join(dash.calls), std::string("finish;"), "a '-' name reaches no engine");
  }

  // stats reports the wall time of the previous command, 0 before any.
  {
    FakeEngine engine;
    engine.run_sleep_ms = 20;
    std::istringstream in("stats\nrun\nstats\n");
    std::ostringstream out, err;
    aig::cli::run_command_loop(engine, in, out, err, {.mode = Mode::batch});
    const auto text = out.str();
    expect_eq(text.starts_with("ands=7 depth=3 pis=2 pos=1 last_ms=0.000\nok\n"), true,
              "first stats has no previous command");
    expect_eq(std::regex_match(text, std::regex("(ands=7 depth=3 pis=2 pos=1 last_ms=[0-9]+\\.[0-9]{3}\nok\n"
                                                 ")ok\n(?:ands=7 depth=3 pis=2 pos=1 last_ms=[0-9]+\\.[0-9]{3}\nok\n)")),
              true, "stats line format");
    std::smatch last;
    expect_eq(std::regex_search(text, last, std::regex("last_ms=([0-9.]+)\nok\n$")) &&
                  std::stod(last[1]) >= 20.0,
              true, "stats reports the time of the previous command");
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
