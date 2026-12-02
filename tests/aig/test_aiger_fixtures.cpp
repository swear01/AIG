// ASCII fixtures against their independently converted binary twins
// (aigtoaig from the AIGER tools; see tests/fixtures/aiger/README.md).
// Also writes our export of every fixture to the output directory given as
// argv[1] so it can be checked with ABC `cec -n`.
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>

#include "aig/aiger.hpp"
#include "aig/canon.hpp"
#include "test_util.hpp"

using namespace aig;
using aig::test::finish;
using aig::test::truth_tables;

namespace {

std::string read_file(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) {
    std::println(stderr, "cannot open '{}'", p.string());
    ++aig::test::g_failures;
    return {};
  }
  return std::string((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
}

struct Fixture {
  const char* name;
  std::uint32_t pis, pos, ands;  // canonical counts
};

constexpr Fixture kFixtures[] = {
    {"empty", 0, 0, 0},     {"and2", 2, 1, 1},    {"const_neg", 2, 6, 1},
    {"shared_dup", 3, 5, 3}, {"nontopo", 3, 2, 4},
};

}  // namespace

int main(int argc, char** argv) {
  const std::filesystem::path dir = AIG_FIXTURE_DIR;
  const std::filesystem::path out_dir =
      argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path();
  if (!out_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
      std::println(stderr, "cannot create '{}': {}", out_dir.string(), ec.message());
      ++aig::test::g_failures;
    }
  }

  for (const Fixture& f : kFixtures) {
    auto ascii = read_aiger_file(dir / (std::string(f.name) + ".aag"));
    auto binary = read_aiger_file(dir / (std::string(f.name) + ".aig"));
    CHECK_OK(ascii);
    CHECK_OK(binary);
    if (!ascii || !binary) continue;
    CHECK_OK(check_canonical(*ascii));
    CHECK(ascii->num_pis == f.pis && ascii->num_pos() == f.pos &&
          ascii->num_ands() == f.ands);
    CHECK(binary->num_pis == f.pis && binary->num_pos() == f.pos);
    if (truth_tables(*ascii) != truth_tables(*binary)) {
      std::println(stderr, "{}: ASCII and aigtoaig binary differ", f.name);
      ++aig::test::g_failures;
    }
    // Import -> export -> import -> export is byte stable.
    auto bytes = write_aiger(*ascii);
    CHECK_OK(bytes);
    if (!bytes) continue;
    auto again = read_aiger(*bytes);
    CHECK_OK(again);
    if (!again) continue;
    CHECK(*again == *ascii);
    auto rewritten = write_aiger(*again);
    CHECK(rewritten && *rewritten == *bytes);
    if (!out_dir.empty()) {
      CHECK_OK(write_aiger_file(*ascii, out_dir / (std::string(f.name) + ".aig")));
    }
  }

  // Redundant random graph (3000 ANDs with repeated pairs, x&x, x&!x and
  // dangling nodes) against ABC `&r redundant.aig; &st; &w`: our canonical
  // graph equals ABC's node for node, and our export is a byte prefix of
  // ABC's file (ABC appends a comment section).
  {
    auto ours = read_aiger_file(dir / "redundant.aig");
    const std::string abc_bytes = read_file(dir / "redundant_abc_rehash.aig");
    auto abc = parse_aiger(abc_bytes);
    CHECK_OK(ours);
    CHECK_OK(abc);
    if (ours && abc) {
      CHECK(ours->num_ands() == 190);
      CHECK(*ours == *abc);
      auto bytes = write_aiger(*ours);
      CHECK_OK(bytes);
      CHECK(bytes && abc_bytes.starts_with(*bytes));
      auto raw = parse_aiger(read_file(dir / "redundant.aig"));
      CHECK_OK(raw);
      if (raw) CHECK(truth_tables(*ours) == truth_tables(*raw));
    }
  }
  return finish("test_aiger_fixtures");
}
