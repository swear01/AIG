#include <chrono>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>

#include "aig/aiger.hpp"
#include "aig/canon.hpp"
#include "../aig/test_util.hpp"
#include "process.hpp"

namespace {

std::string read_bytes(const char* path) {
  std::ifstream stream(path, std::ios::binary);
  CHECK(stream.good());
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void verify_snapshot(const char* path, const aig::Aig& input, std::uint32_t bound,
                     bool must_reduce) {
  const auto output = aig::parse_aiger(read_bytes(path));
  CHECK_OK(output);
  if (!output) return;
  CHECK_OK(aig::check_canonical(*output));
  CHECK(aig::depth(*output) <= bound);
  if (must_reduce) {
    CHECK(output->num_ands() < input.num_ands());
  } else {
    CHECK(output->num_ands() == input.num_ands());
  }
  CHECK(output->num_pis == input.num_pis);
  CHECK(output->num_pos() == input.num_pos());
  if (output->num_pis == input.num_pis)
    CHECK(aig::test::truth_tables(*output) == aig::test::truth_tables(input));
  const auto canon = aig::canonicalize(*output);
  CHECK_OK(canon);
  if (canon) CHECK(*canon == *output);
}

aig::test::ProcessResult run(const char* threads, const std::string& script) {
  auto result = aig::test::run_process({AIG_EXECUTABLE, "-t", threads}, script,
                                      std::chrono::seconds(20));
  CHECK(result.started && !result.timed_out);
  return result;
}

}  // namespace

int main() {
  using aig::lit_not;
  auto input = aig::Aig::with_inputs(7);
  const auto x = input.pi_lit(0);
  const auto ab = input.add_and(input.pi_lit(1), input.pi_lit(2));
  const auto xc = input.add_and(x, lit_not(input.pi_lit(3)));
  const auto de = input.add_and(input.pi_lit(4), input.pi_lit(5));
  const auto xf = input.add_and(x, lit_not(input.pi_lit(6)));
  const auto left = input.add_and(ab, xc);
  const auto right = input.add_and(de, xf);
  input.add_po(lit_not(input.add_and(lit_not(left), lit_not(right))));
  input.add_po(x);
  CHECK_OK(aig::write_aiger_file(input, "refactor_case.aig"));

  const auto single = run("1",
      "refactor\n"
      "read refactor_case.aig\n"
      "write refactor_before.aig\n"
      "refactor -N 1\n"
      "refactor -N 13\n"
      "refactor -N\n"
      "refactor --max-depth 2\n"
      "write refactor_after_errors.aig\n"
      "refactor -N 2 -l --max-depth 4\n"
      "write refactor_small_cut.aig\n"
      "refactor\n"
      "write refactor_depth_3.aig\n"
      "refactor -l --max-depth 4\n"
      "write refactor_optimized.aig\n"
      "read refactor_optimized.aig\n"
      "write refactor_roundtrip.aig\n");
  CHECK(single.exit_code == 1);
  int errors = 0;
  int successes = 0;
  std::istringstream lines(single.out);
  for (std::string line; std::getline(lines, line);) {
    errors += line.starts_with("error: ");
    successes += line == "ok";
  }
  CHECK(errors == 5);
  CHECK(successes == 11);
  CHECK(read_bytes("refactor_before.aig") == read_bytes("refactor_after_errors.aig"));
  verify_snapshot("refactor_small_cut.aig", input, 4, false);
  verify_snapshot("refactor_depth_3.aig", input, 3, false);

  // Factoring the common x removes an AND and needs one more root level.
  verify_snapshot("refactor_optimized.aig", input, 4, true);
  CHECK(read_bytes("refactor_optimized.aig") == read_bytes("refactor_roundtrip.aig"));

  const auto multi = run("4",
      "read refactor_case.aig\n"
      "refactor -N 12 -z -l --max-depth 4\n"
      "write refactor_zero_gain.aig\n");
  CHECK(multi.exit_code == 0);
  CHECK(multi.out == "ok\nok\nok\n");
  verify_snapshot("refactor_zero_gain.aig", input, 4, true);
  auto chain = aig::Aig::with_inputs(4);
  const auto pair = chain.add_and(chain.pi_lit(0), chain.pi_lit(1));
  const auto triple = chain.add_and(pair, chain.pi_lit(2));
  chain.add_po(chain.add_and(triple, chain.pi_lit(3)));
  CHECK_OK(aig::write_aiger_file(chain, "refactor_chain.aig"));
  const auto zero = run("1",
      "read refactor_chain.aig\n"
      "refactor\n"
      "write refactor_chain_positive.aig\n"
      "refactor -z\n"
      "write refactor_chain_zero.aig\n");
  CHECK(zero.exit_code == 0);
  CHECK(read_bytes("refactor_chain.aig") == read_bytes("refactor_chain_positive.aig"));
  CHECK(read_bytes("refactor_chain_positive.aig") != read_bytes("refactor_chain_zero.aig"));
  verify_snapshot("refactor_chain_zero.aig", chain, 3, false);

  return aig::test::finish("refactor_test");
}
