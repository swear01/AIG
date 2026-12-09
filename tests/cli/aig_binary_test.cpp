// End-to-end checks of the `aig` executable: batch vs interactive exit
// codes, markers, comments, and no prompt when stdin is a pipe.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <print>
#include <regex>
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

// `stats` ends with the wall time of the previous command, which varies between runs.
std::string strip_last_ms(std::string text) {
  return std::regex_replace(text, std::regex(" last_ms=[0-9]+\\.[0-9]{3}"), "");
}

aig::test::ProcessResult aig_run(std::vector<std::string> args, const std::string& input) {
  args.insert(args.begin(), AIG_EXECUTABLE);
  auto r = aig::test::run_process(args, input, std::chrono::seconds(20));
  if (!r.started || r.timed_out) {
    std::println(stderr, "FAIL: could not run aig: {}", r.error);
    ++failures;
  }
  r.out = strip_last_ms(r.out);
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

void cpu_balance_commands() {
  // The eight-input chain shares its first AND with an inverted PO and with
  // (shared & !d) & d. The chain itself is also exposed in both phases.
  write_script("aig_binary_test_balance.aag",
               "aag 17 8 0 5 9\n2\n4\n6\n8\n10\n12\n14\n16\n"
               "30\n19\n34\n31\n1\n"
               "18 2 4\n20 18 6\n22 20 8\n24 22 10\n26 24 12\n28 26 14\n30 28 16\n"
               "32 18 9\n34 32 8\n");
  auto r = aig_run({"-t", "1"},
                   "read aig_binary_test_balance.aag\n"
                   "balance --max-depth 6\nstats\n"
                   "b --max-depth 7\nstats\n"
                   "write aig_binary_test_balanced.aig\n"
                   "read aig_binary_test_balanced.aig\n"
                   "write aig_binary_test_balanced_reimport.aig\n"
                   "balance -l\n");
  expect_eq(r.exit_code.value_or(-1), 1, "balance reports rejected depth bound");
  expect_eq(r.out.starts_with("ok\nerror: ") &&
                r.out.ends_with("\nands=9 depth=7 pis=8 pos=5\nok\n"
                                "ok\nands=7 depth=3 pis=8 pos=5\nok\n"
                                "ok\nok\nok\nok\n"),
            true, "balance preserves input on error and reduces chain depth");

  std::ifstream output("aig_binary_test_balanced.aig", std::ios::binary);
  std::string header;
  std::getline(output, header);
  std::uint32_t chain = 0, shared = 0, contradiction = 1, inverse = 0, one = 0;
  output >> chain >> shared >> contradiction >> inverse >> one;
  expect_eq(static_cast<bool>(output) && (chain ^ 1u) == inverse && (shared & 1u) == 1u &&
                contradiction == 0 && one == 1,
            true, "balance preserves ordered output phases and folds contradiction");

  output.seekg(0);
  std::ifstream reimport("aig_binary_test_balanced_reimport.aig", std::ios::binary);
  expect_eq(static_cast<bool>(output) && static_cast<bool>(reimport) &&
                std::equal(std::istreambuf_iterator<char>(output), {},
                           std::istreambuf_iterator<char>(reimport), {}),
            true, "balanced AIG is canonical after reimport");

  // Sharing the first PO (a & d) in the second (a & b & d)
  // saves one AND and adds a level because d arrives at level 2.
  write_script("aig_binary_test_balance_slack.aag",
               "aag 10 5 0 2 5\n2\n4\n6\n8\n10\n16\n20\n"
               "12 2 4\n14 6 12\n16 8 14\n18 8 10\n20 14 18\n");
  auto sharing = aig_run({"-t", "1"},
                         "read aig_binary_test_balance_slack.aag\nbalance -l\nstats\n"
                         "read aig_binary_test_balance_slack.aag\nbalance -l --max-depth 4\nstats\n");
  expect_eq(sharing.out, "ok\nok\nands=5 depth=3 pis=5 pos=2\nok\n"
                         "ok\nok\nands=4 depth=4 pis=5 pos=2\nok\n",
            "balance -l uses extra depth only within the bound");
  expect_eq(sharing.exit_code.value_or(-1), 0, "balance -l exit");
}

void parallel_balance_commands() {
  // Layer order spreads each tree across worker chunks. Inverted POs and
  // fanins keep ANDs at the tree boundaries.
  constexpr std::uint32_t cones = 8192, pis = 6 * cones, ands = 5 * cones;
  constexpr std::uint32_t first_and = pis + 1;
  {
    std::ofstream fixture("aig_binary_test_parallel_balance.aag");
    std::println(fixture, "aag {} {} 0 {} {}", pis + ands, pis, 2 * cones, ands);
    for (std::uint32_t id = 1; id <= pis; ++id) std::println(fixture, "{}", 2 * id);
    for (std::uint32_t c = 0; c < cones; ++c)
      std::println(fixture, "{}\n{}", 2 * (first_and + c) + 1,
                   2 * (first_and + 4 * cones + c));
    for (std::uint32_t layer = 0; layer < 5; ++layer) {
      for (std::uint32_t c = 0; c < cones; ++c) {
        const auto id = first_and + layer * cones + c;
        const auto a = layer == 0 ? 6 * c + 1 : id - cones;
        const auto b = 6 * c + layer + 2;
        std::println(fixture, "{} {} {}", 2 * id, 2 * a + (layer == 3), 2 * b);
      }
    }
  }
  auto r = aig_run({"-t", "16"},
                   "read aig_binary_test_parallel_balance.aag\n"
                   "balance --max-depth 5\nstats\n");
  expect_eq(r.out, "ok\nok\nands=40960 depth=3 pis=49152 pos=16384\nok\n",
            "parallel balance collects trees spanning chunks");
  expect_eq(r.exit_code.value_or(-1), 0, "parallel balance exit");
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

  auto balanced = aig_run({"--backend", "gpu", "-t", "1"},
                        "read \"" + input.string() + "\"\nbalance\nstats\nrewrite\nstats\n"
                        "read \"" + small + "\"\nb\nstats\n");
  expect_eq(balanced.out, std::string("ok\nok\n") + rewritten_stats + "ok\n" + rewritten_stats +
              "ok\nok\n" + tiny_stats,
          "GPU balance publishes a snapshot for rewrite and balances a small CPU graph");
  expect_eq(balanced.exit_code.value_or(-1), 0, "GPU balance commands exit");

  auto resub = aig_run({"--backend", "gpu", "-t", "1"},
                      "read \"" + input.string() + "\"\nresub -N 0\nstats\n"
                      "resub -K 12\nstats\nrewrite\nstats\n");
  expect_eq(resub.out, std::string("ok\nok\n") + rewritten_stats + "ok\n" + rewritten_stats +
                           "ok\n" + rewritten_stats,
            "resub device commits and subsequent rewrite use the latest snapshot");
  expect_eq(resub.exit_code.value_or(-1), 0, "GPU resub pipeline exit");

  auto fraig = aig_run({"--backend", "gpu", "-t", "1"},
                       "read \"" + input.string() + "\"\nfraig -v --rounds 0\nstats\n"
                       "rewrite\nstats\nfraig --max-depth 0\nstats\n");
  expect_eq(fraig.out.starts_with("ok\nfraig: round=1 "), true, "GPU fraig reports its rounds");
  expect_eq(fraig.out.ends_with(std::string("ok\n") + rewritten_stats + "ok\n" + rewritten_stats),
            true, "rewrite and fraig use the snapshot the fraig published");
  expect_eq(fraig.exit_code.value_or(-1), 0, "GPU fraig pipeline exit");

  // An AND chain of eight inputs: rewrite -d takes it to depth 4, then 3, and rewrite continues
  // from that snapshot.
  std::string chain_text = "aag 15 8 0 1 7\n";
  for (std::uint32_t i = 1; i <= 8; ++i) chain_text += std::format("{}\n", 2 * i);
  chain_text += "30\n18 2 4\n";
  for (std::uint32_t i = 0; i < 6; ++i)
    chain_text += std::format("{} {} {}\n", 20 + 2 * i, 18 + 2 * i, 6 + 2 * i);
  const auto chain = write_script("aig_binary_test_chain.aag", chain_text);
  auto sop = aig_run({"--backend", "gpu", "-t", "1"},
                     "read \"" + chain.string() + "\"\nrewrite -d -v --rounds 0\nstats\n"
                     "rewrite\nstats\nrewrite -d --max-depth 2\nstats\n");
  constexpr auto balanced_chain = "ands=7 depth=3 pis=8 pos=1\nok\n";
  expect_eq(sop.out.starts_with("ok\nrewrite -d: round=1 ands=7->7 depth=7->4 "), true,
            "GPU rewrite -d reports its rounds");
  expect_eq(sop.out.ends_with(std::string("ok\n") + balanced_chain + "ok\n" + balanced_chain +
                              "error: --max-depth 2 is below the current depth 3\n" +
                              balanced_chain),
            true, "rewrite uses the snapshot rewrite -d published");
  expect_eq(sop.exit_code.value_or(-1), 1, "GPU rewrite -d pipeline exit");

  // A checkpoint of the graph just read is taken on the device; restore returns to it and
  // later passes continue from there.
  auto cp = aig_run({"--backend", "gpu", "-t", "1"},
                    "read \"" + chain.string() + "\"\ncheckpoint start\nrewrite -d --rounds 0\n"
                    "checkpoint low\nstats\nrestore start\nstats\nrestore low\nstats\n"
                    "restore nope\ndiscard start\nrestore start\ncheckpoints\n");
  constexpr auto chain_stats = "ands=7 depth=7 pis=8 pos=1\nok\n";
  expect_eq(cp.out, std::string("ok\nok\nok\nok\n") + balanced_chain + "ok\n" + chain_stats + "ok\n" +
                        balanced_chain + "error: no checkpoint named 'nope'\nok\n"
                        "error: no checkpoint named 'start'\n"
                        "checkpoint name=low ands=7 depth=3 bytes=0 storage=live\n"
                        "checkpoints count=1 bytes=0 graph_bytes=132\nok\n",
            "GPU checkpoints");
  std::filesystem::remove(chain);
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
  {
    const std::string fixture = std::string(AIG_FIXTURE_DIR) + "/and2.aig";
    auto r = aig_run({"-t", "1"}, "read " + fixture + "\nresub -K 12 -N 0 -l -z\nstats\n");
    expect_eq(r.exit_code.value_or(-1), 0, "resub command runs");
    expect_eq(r.out, std::string("ok\nok\nands=1 depth=1 pis=2 pos=1\nok\n"), "resub markers");
    auto bad = aig_run({}, "read " + fixture +
                           "\nresub -K 13\nresub -N 3\nresub --max-depth 0\nstats\n");
    expect_eq(bad.exit_code.value_or(0), 1, "resub rejects invalid arguments and depth limit");
    expect_eq(std::count(bad.out.begin(), bad.out.end(), '\n'), 6, "resub sends one marker");
    expect_eq(bad.out.ends_with("ands=1 depth=1 pis=2 pos=1\nok\n"), true,
              "rejected resub preserves the snapshot");
  }
  {
    const std::string fixture = std::string(AIG_FIXTURE_DIR) + "/and2.aig";
    auto r = aig_run({"-t", "1"}, "read " + fixture + "\nfraig\nstats\n");
    expect_eq(r.out, std::string("ok\nerror: fraig requires --backend gpu\n"
                                 "ands=1 depth=1 pis=2 pos=1\nok\n"),
              "the CPU backend refuses fraig and keeps the graph");
    expect_eq(r.exit_code.value_or(0), 1, "refused fraig exit");
  }
  {
    const std::string fixture = std::string(AIG_FIXTURE_DIR) + "/and2.aig";
    auto r = aig_run({"-t", "1"}, "read " + fixture + "\nrewrite -d\nstats\n");
    expect_eq(r.out, std::string("ok\nerror: rewrite -d requires --backend gpu\n"
                                 "ands=1 depth=1 pis=2 pos=1\nok\n"),
              "the CPU backend refuses rewrite -d and keeps the graph");
    expect_eq(r.exit_code.value_or(0), 1, "refused rewrite -d exit");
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

  cpu_balance_commands();
  parallel_balance_commands();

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
