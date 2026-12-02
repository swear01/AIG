// End-to-end checks of the `aig` executable: batch vs interactive exit
// codes, markers, comments, and no prompt when stdin is a pipe.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <print>
#include <string>
#include <vector>

#include "process.hpp"

namespace {

int failures = 0;

template <class A, class B>
void expect_eq(const A& got, const B& want, const char* what) {
  if (!(got == want)) {
    std::println(stderr, "FAIL: {}\n--- got ---\n{}\n--- want ---\n{}", what, got, want);
    ++failures;
  }
}

aig::test::ProcessResult aig_run(std::vector<std::string> args, const std::string& input) {
  args.insert(args.begin(), AIG_EXECUTABLE);
  auto r = aig::test::run_process(args, input, std::chrono::seconds(20));
  if (!r.started || r.timed_out) {
    std::println(stderr, "FAIL: could not run aig: {}", r.error);
    ++failures;
  }
  return r;
}

std::filesystem::path write_script(const char* name, const std::string& text) {
  auto path = std::filesystem::current_path() / name;
  std::ofstream out(path);
  out << text;
  if (!out) {
    std::println(stderr, "FAIL: cannot write script {}", path.string());
    ++failures;
  }
  return path;
}

#ifdef AIG_BINARY_TEST_CUDA
void gpu_snapshot_commands() {
  // Disjoint (a & b) & (a & !b) cones exercise device rewrite and converge
  // to a graph containing only inputs and constant outputs.
  constexpr std::uint32_t cones = 4096;
  constexpr std::uint32_t first_and = 2 * cones + 1;
  const auto input = std::filesystem::current_path() / "aig_binary_test_gpu.aag";
  {
    std::ofstream fixture(input);
    std::println(fixture, "aag {} {} 0 {} {}", 5 * cones, 2 * cones, cones, 3 * cones);
    for (std::uint32_t i = 1; i <= 2 * cones; ++i) std::println(fixture, "{}", 2 * i);
    for (std::uint32_t i = 0; i < cones; ++i)
      std::println(fixture, "{}", 2 * (first_and + 3 * i + 2));
    for (std::uint32_t i = 0; i < cones; ++i) {
      const std::uint32_t a = 4 * i + 2, b = a + 2, left = 2 * (first_and + 3 * i);
      std::println(fixture, "{} {} {}\n{} {} {}\n{} {} {}", left, a, b, left + 2, a, b + 1,
                   left + 4, left, left + 2);
    }
    fixture.close();
    expect_eq(static_cast<bool>(fixture), true, "write device fixture");
  }
  constexpr auto rewritten_stats = "ands=0 depth=0 pis=8192 pos=4096\nok\n";
  constexpr auto tiny_stats = "ands=1 depth=1 pis=2 pos=1\nok\n";
  const std::string small = std::string(AIG_FIXTURE_DIR) + "/and2.aig";
  auto r = aig_run({"--backend", "gpu", "-t", "1"},
                   "read \"" + input.string() + "\"\nrewrite --rounds 0\nstats\n"
                   "read aig_binary_test_missing_input.aig\nstats\n"
                   "write aig_binary_test_gpu_result.aig\nrewrite -z --rounds 2\nstats\n"
                   "read \"" + small + "\"\nstats\nrewrite --rounds 2\nstats\n");
  expect_eq(r.out.starts_with(std::string("ok\nok\n") + rewritten_stats + "error: "), true,
            "GPU converges and reports failed read");
  expect_eq(r.out.ends_with(std::string(rewritten_stats) + "ok\nok\n" + rewritten_stats +
                            "ok\n" + tiny_stats + "ok\n" + tiny_stats),
            true, "GPU snapshot survives failed read and is replaced by successful read");
  expect_eq(r.exit_code.value_or(-1), 1, "GPU interactive exit after failed read");

  auto cpu = aig_run({"--backend", "cpu", "-t", "1"},
                     "read aig_binary_test_gpu_result.aig\nstats\nread \"" + small +
                     "\"\nrewrite\nstats\n");
  expect_eq(cpu.out, std::string("ok\n") + rewritten_stats + "ok\nok\n" + tiny_stats,
            "CPU backend starts independently and reads the device output");
  expect_eq(cpu.exit_code.value_or(-1), 0, "CPU backend exit");
}
#endif

}  // namespace

int main() {
  // Interactive over a pipe: errors continue, prompt suppressed, exit 1.
  {
    auto r = aig_run({}, "# comment\n\nstats\nrun\nnope\n");
    // Only the marker shape is pinned; messages come from the engine.
    expect_eq(r.out.starts_with("error: ") && r.out.ends_with("error: unknown command 'nope'\n"), true,
              "interactive markers");
    expect_eq(std::count(r.out.begin(), r.out.end(), '\n'), 3, "one marker per command");
    expect_eq(r.err, std::string(), "no prompt on a pipe");
    expect_eq(r.exit_code.value_or(-1), 1, "interactive exit after errors");
  }
  // Interactive with only comments and blank lines: exit 0, no output.
  {
    auto r = aig_run({}, "# only comments\n\n   \n");
    expect_eq(r.out, std::string(), "comments only output");
    expect_eq(r.exit_code.value_or(-1), 0, "comments only exit");
  }
  // Real engine: read, stats, write through the executable.
  {
    const std::string fixture = std::string(AIG_FIXTURE_DIR) + "/and2.aig";
    auto r = aig_run({}, "read " + fixture + "\nstats\nwrite aig_binary_test_out.aig\nrewrite\n");
    expect_eq(r.out.starts_with("ok\nands=1 depth=1 pis=2 pos=1\nok\nok\n"), true, "read/stats/write");
    expect_eq(r.out.ends_with("ok\n"), true, "rewrite runs");
    expect_eq(std::filesystem::exists("aig_binary_test_out.aig"), true, "write created file");
  }
  // The global thread limit accepts positive integers.
  {
    const std::string fixture = std::string(AIG_FIXTURE_DIR) + "/and2.aig";
    auto r = aig_run({"-t", "1"}, "read " + fixture + "\nrewrite\n");
    expect_eq(r.out, std::string("ok\nok\n"), "rewrite with one thread");
    expect_eq(r.exit_code.value_or(-1), 0, "valid thread limit exit");
    for (const char* threads : {"0", "-1", "1.5"}) {
      auto bad = aig_run({"--threads", threads}, "");
      expect_eq(bad.exit_code.value_or(0) != 0, true, "invalid thread limit exit");
    }
  }
  // Batch: stops at the first error with a non-zero exit.
  {
    auto script = write_script("aig_binary_test_batch.aig", "# batch\n\nread x.aig\nstats\n");
    auto r = aig_run({"-f", script.string()}, "");
    expect_eq(std::count(r.out.begin(), r.out.end(), '\n'), 1, "batch stops after first error");
    expect_eq(r.out.starts_with("error: "), true, "batch error marker");
    expect_eq(r.exit_code.value_or(-1), 1, "batch exit after error");
  }
  // Batch with only comments succeeds.
  {
    auto script = write_script("aig_binary_test_empty.aig", "# nothing\n\n");
    auto r = aig_run({"-f", script.string()}, "run\n");  // stdin ignored in batch mode
    expect_eq(r.out, std::string(), "batch ignores stdin");
    expect_eq(r.exit_code.value_or(-1), 0, "batch comments only exit");
  }
  // Missing script and bad command-line arguments.
  {
    auto r = aig_run({"-f", "/nonexistent/script.aig"}, "");
    expect_eq(r.exit_code.value_or(0) != 0, true, "missing script exit");
    auto u = aig_run({"--bogus"}, "");
    expect_eq(u.exit_code.value_or(0) != 0, true, "unknown option exit");
  }

#ifdef AIG_BINARY_TEST_CUDA
  gpu_snapshot_commands();
#else
  {
    auto no_cuda = aig_run({"--backend", "gpu"}, "");
    expect_eq(no_cuda.exit_code.value_or(-1), 1, "GPU backend unavailable in CPU build");
  }
#endif

  if (failures == 0) std::println("aig binary ok");
  return failures == 0 ? 0 : 1;
}
