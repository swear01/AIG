// AIGER parsing and writing on hand-written inputs, including malformed ones.
#include <csignal>
#include <filesystem>
#include <format>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include "aig/aiger.hpp"
#include "aig/canon.hpp"
#include "test_util.hpp"

using namespace aig;
using namespace std::string_view_literals;
using aig::test::finish;

namespace {

void expect_error(std::string_view data, ErrorCode code, int line,
                  ReadOptions options = {}) {
  auto r = parse_aiger(data, options);
  if (r) {
    std::println(stderr, "line {}: expected an error, parse succeeded", line);
    ++aig::test::g_failures;
  } else if (r.error().code != code) {
    std::println(stderr, "line {}: wrong error code {} ({})", line,
                 static_cast<int>(r.error().code), r.error().message);
    ++aig::test::g_failures;
  }
}

#define EXPECT_ERROR(data, code, ...) expect_error(data, code, __LINE__ __VA_OPT__(, ) __VA_ARGS__)

}  // namespace

int main() {
  // --- well-formed inputs -------------------------------------------------
  {
    // ASCII with symbols and a comment; constant fanin kept by parse.
    auto g = parse_aiger("aag 3 2 0 2 1\n2\n4\n6\n1\n6 2 4\ni0 a\no0 f\nc\nhello\n");
    CHECK_OK(g);
    if (!g) return finish("test_aiger");
    CHECK(g->num_pis == 2 && g->num_ands() == 1 && g->pos == std::vector<Lit>{6, 1});
    CHECK(g->fanin0[3] == 2 && g->fanin1[3] == 4);
  }
  {
    // Binary with symbols and comment after the AND section.
    auto g = parse_aiger("aig 3 2 0 1 1\n7\n\x02\x02i0 x\nc\nz\n"sv);
    CHECK_OK(g);
    if (!g) return finish("test_aiger");
    CHECK(g->num_ands() == 1 && g->pos == std::vector<Lit>{7});
    CHECK(g->fanin0[3] == 2 && g->fanin1[3] == 4);
  }
  {
    // AIGER 1.9 header with zero B C J F fields.
    CHECK_OK(parse_aiger("aag 0 0 0 0 0 0 0 0 0\n"));
    CHECK_OK(parse_aiger("aig 0 0 0 0 0 0\n"));
  }
  {
    // Non-topological ASCII: Kahn, smallest ready file variable first.
    // Inputs are vars 2, 1, 3; ANDs are listed as vars 9, 8, 4, 7.
    auto g = parse_aiger(
        "aag 9 3 0 2 4\n4\n2\n6\n18\n17\n18 16 14\n16 8 7\n8 2 4\n14 5 6\n");
    CHECK_OK(g);
    if (!g) return finish("test_aiger");
    // var2 -> node 1, var1 -> node 2, var3 -> node 3; order var4, 7, 8, 9.
    CHECK(g->num_nodes() == 8);
    CHECK(g->fanin0[4] == 4 && g->fanin1[4] == 2);    // var4 = v1 & v2
    CHECK(g->fanin0[5] == 3 && g->fanin1[5] == 6);    // var7 = !v2 & v3
    CHECK(g->fanin0[6] == 8 && g->fanin1[6] == 7);    // var8 = var4 & !v3
    CHECK(g->fanin0[7] == 12 && g->fanin1[7] == 10);  // var9 = var8 & var7
    CHECK((g->pos == std::vector<Lit>{14, 13}));
  }
  {
    // Line-topological ASCII with unsorted variables keeps line order.
    auto g = parse_aiger("aag 4 2 0 2 2\n2\n4\n8\n6\n8 2 4\n6 3 5\n");
    CHECK_OK(g);
    if (!g) return finish("test_aiger");
    CHECK(g->fanin0[3] == 2 && g->fanin0[4] == 3);
    CHECK((g->pos == std::vector<Lit>{6, 8}));
  }
  {
    // Unused variable indices below M are allowed in ASCII.
    auto g = parse_aiger("aag 10 1 0 1 0\n20\n21\n");
    CHECK_OK(g);
    if (!g) return finish("test_aiger");
    CHECK(g->num_pis == 1 && g->pos == std::vector<Lit>{3});
  }
  {
    // Writer: canonical graph round-trips byte for byte; large deltas use
    // multi-byte varints.
    Aig g = Aig::with_inputs(200);
    const Lit x = g.add_and(g.pi_lit(0), g.pi_lit(199));
    g.add_po(g.add_and(x, g.pi_lit(3)));
    g.add_po(lit_not(x));
    g.add_po(kLitFalse);
    auto c = canonicalize(g);
    CHECK_OK(c);
    if (!c) return finish("test_aiger");
    auto bytes = write_aiger(*c);
    CHECK_OK(bytes);
    if (!bytes) return finish("test_aiger");
    auto back = parse_aiger(*bytes);
    CHECK_OK(back);
    if (!back) return finish("test_aiger");
    CHECK(*back == *c);
    auto rewritten = write_aiger(*back);
    CHECK(rewritten && *rewritten == *bytes);
    CHECK(bytes->starts_with("aig 202 200 0 3 2\n"));
  }
  {
    // Writer rejects a non-topological graph.
    Aig g = Aig::with_inputs(1);
    g.add_and(make_lit(3), make_lit(1));
    CHECK(!write_aiger(g));
  }
  {
    // Files.
    CHECK_ERR(read_aiger_file("/nonexistent/x.aig"), ErrorCode::kIo);
  }
  {
    // A file larger than the streaming window reads the same as its bytes,
    // and a truncated copy is a format error.
    std::mt19937 rng(7);
    Aig g = Aig::with_inputs(64);
    for (std::uint32_t k = 0; k < 400000; ++k) {
      const std::uint32_t n = g.num_nodes();
      g.add_and(make_lit(rng() % n, rng() & 1), make_lit(rng() % n, rng() & 1));
    }
    g.add_po(make_lit(g.num_nodes() - 1));
    auto bytes = write_aiger(g);
    CHECK_OK(bytes);
    if (!bytes) return finish("test_aiger");
    CHECK(bytes->size() > (std::size_t{1} << 20));
    const auto dir = std::filesystem::temp_directory_path();
    const auto full = dir / "aig_test_reader_full.aig";
    const auto cut = dir / "aig_test_reader_cut.aig";
    std::ofstream(full, std::ios::binary).write(bytes->data(), static_cast<std::streamsize>(bytes->size()));
    std::ofstream(cut, std::ios::binary).write(bytes->data(), static_cast<std::streamsize>(bytes->size() / 2));
    auto from_file = read_aiger_file(full);
    auto from_bytes = read_aiger(*bytes);
    CHECK_OK(from_file);
    CHECK_OK(from_bytes);
    CHECK(from_file && from_bytes && *from_file == *from_bytes);
    // The raw reader keeps the duplicate and unreachable ANDs the random graph has.
    auto raw_file = parse_aiger_file(full);
    auto raw_bytes = parse_aiger(*bytes);
    CHECK_OK(raw_file);
    CHECK(raw_file && raw_bytes && *raw_file == *raw_bytes);
    CHECK(raw_file && from_file && raw_file->num_nodes() > from_file->num_nodes());
    CHECK_ERR(read_aiger_file(cut), ErrorCode::kFormat);
    CHECK_ERR(parse_aiger_file(cut), ErrorCode::kFormat);
    std::filesystem::remove(full);
    std::filesystem::remove(cut);
  }

  {
    // An ASCII file: a duplicate AND (8 = 6) and an unreachable one (10) stay in the raw
    // graph and go in the canonical one.
    const std::string text = "aag 5 2 0 1 3\n2\n4\n8\n6 2 4\n8 4 2\n10 3 5\n";
    const auto path = std::filesystem::temp_directory_path() / "aig_test_reader_raw.aag";
    std::ofstream(path, std::ios::binary) << text;
    auto raw_file = parse_aiger_file(path);
    auto raw_bytes = parse_aiger(text);
    auto canonical_file = read_aiger_file(path);
    auto canonical_bytes = read_aiger(text);
    CHECK_OK(raw_file);
    CHECK_OK(canonical_file);
    CHECK(raw_file && raw_bytes && *raw_file == *raw_bytes);
    CHECK(canonical_file && canonical_bytes && *canonical_file == *canonical_bytes);
    CHECK(raw_file && raw_file->num_ands() == 3);
    CHECK(canonical_file && canonical_file->num_ands() == 1);
    std::filesystem::remove(path);
  }

  // --- malformed inputs ---------------------------------------------------
  EXPECT_ERROR("", ErrorCode::kFormat);
  EXPECT_ERROR("aig", ErrorCode::kFormat);
  EXPECT_ERROR("aiger 0 0 0 0 0\n", ErrorCode::kFormat);
  EXPECT_ERROR("aag 1 1 0 1\n2\n2\n", ErrorCode::kFormat);         // missing A
  EXPECT_ERROR("aag 0 0 0 0 0", ErrorCode::kFormat);               // no newline
  EXPECT_ERROR("aag 0 0 0 0 0 \n", ErrorCode::kFormat);            // trailing space
  EXPECT_ERROR("aag 0  0 0 0 0\n", ErrorCode::kFormat);            // double space
  EXPECT_ERROR("aag -1 0 0 0 0\n", ErrorCode::kFormat);
  EXPECT_ERROR("aag 0 0 0 0 0 0 0 0 0 0\n", ErrorCode::kFormat);   // too many fields
  EXPECT_ERROR("aag 1 0 1 0 0\n2 3\n", ErrorCode::kUnsupported);   // latch
  EXPECT_ERROR("aig 1 0 1 0 0\n2\n", ErrorCode::kUnsupported);
  EXPECT_ERROR("aag 0 0 0 0 0 1\n", ErrorCode::kUnsupported);      // B
  EXPECT_ERROR("aag 0 0 0 0 0 0 1\n", ErrorCode::kUnsupported);    // C
  EXPECT_ERROR("aag 0 0 0 0 0 0 0 1\n", ErrorCode::kUnsupported);  // J
  EXPECT_ERROR("aig 0 0 0 0 0 0 0 0 1\n", ErrorCode::kUnsupported);  // F
  EXPECT_ERROR("aag 99999999999999999999999 0 0 0 0\n", ErrorCode::kLimit);
  EXPECT_ERROR("aag 2147483647 0 0 0 0\n", ErrorCode::kLimit);     // literals overflow
  EXPECT_ERROR("aag 2147483646 2147483646 0 0 1\n", ErrorCode::kLimit);  // nodes
  EXPECT_ERROR("aig 4611686018427387903 0 0 4611686018427387903 0\n",
               ErrorCode::kLimit);
  // Counts larger than the file could hold fail before allocation.
  EXPECT_ERROR("aig 1000000 0 0 0 1000000\n\x02\x02"sv, ErrorCode::kFormat);
  EXPECT_ERROR("aig 0 0 0 1000000000000 0\n0\n", ErrorCode::kFormat);
  EXPECT_ERROR("aag 1000000 1000000 0 0 0\n2\n", ErrorCode::kFormat);
  // Resource limit from the options.
  EXPECT_ERROR("aag 3 2 0 1 1\n2\n4\n6\n6 2 4\n", ErrorCode::kLimit,
               ReadOptions{.max_nodes = 3});
  CHECK(parse_aiger("aag 3 2 0 1 1\n2\n4\n6\n6 2 4\n", ReadOptions{.max_nodes = 4}));

  // Binary specifics.
  EXPECT_ERROR("aig 4 2 0 1 1\n6\n\x02\x02"sv, ErrorCode::kFormat);  // M != I+A
  EXPECT_ERROR("aig 2 1 0 1 1\n6\n\x01\x00"sv, ErrorCode::kFormat);  // output > 2M+1
  EXPECT_ERROR("aig 2 1 0 0 1\n\x00\x00"sv, ErrorCode::kFormat);     // delta0 = 0
  EXPECT_ERROR("aig 2 1 0 0 1\n\x05\x00"sv, ErrorCode::kFormat);     // delta0 > lhs
  EXPECT_ERROR("aig 2 1 0 0 1\n\x01\x04"sv, ErrorCode::kFormat);     // delta1 > rhs0
  EXPECT_ERROR("aig 2 1 0 0 1\n\x81\x81"sv, ErrorCode::kFormat);     // truncated
  EXPECT_ERROR("aig 2 1 0 0 1\n\xff\xff\xff\xff\x7f\x00"sv, ErrorCode::kFormat);
  EXPECT_ERROR("aig 2 1 0 0 1\n\xff\xff\xff\xff\xff\x01\x00"sv, ErrorCode::kFormat);
  EXPECT_ERROR("aig 2 1 0 1 1\n4 \n\x01\x00"sv, ErrorCode::kFormat); // junk in output line
  EXPECT_ERROR("aig 2 1 0 2 1\n4\n\x01\x00"sv, ErrorCode::kFormat);  // missing output

  // ASCII specifics.
  EXPECT_ERROR("aag 1 1 0 0 0\n3\n", ErrorCode::kFormat);          // odd input
  EXPECT_ERROR("aag 1 1 0 0 0\n0\n", ErrorCode::kFormat);          // constant input
  EXPECT_ERROR("aag 1 1 0 0 0\n4\n", ErrorCode::kFormat);          // input > 2M+1
  EXPECT_ERROR("aag 2 2 0 0 0\n2\n2\n", ErrorCode::kFormat);       // defined twice
  EXPECT_ERROR("aag 2 1 0 0 1\n2\n2 2 2\n", ErrorCode::kFormat);   // AND redefines input
  EXPECT_ERROR("aag 3 1 0 1 0\n2\n6\n", ErrorCode::kFormat);       // undefined output
  EXPECT_ERROR("aag 3 1 0 1 1\n2\n4\n4 2 6\n", ErrorCode::kFormat);  // undefined fanin
  EXPECT_ERROR("aag 3 1 0 1 2\n2\n4\n4 2 6\n6 4 2\n", ErrorCode::kFormat);  // cycle
  EXPECT_ERROR("aag 2 1 0 1 1\n2\n4\n4 4 2\n", ErrorCode::kFormat);  // self loop
  EXPECT_ERROR("aag 2 1 0 0 1\n2\n5 2 2\n", ErrorCode::kFormat);   // odd lhs
  EXPECT_ERROR("aag 2 1 0 0 1\n2\n0 2 2\n", ErrorCode::kFormat);   // lhs 0
  EXPECT_ERROR("aag 2 1 0 0 1\n2\n4 2 6\n", ErrorCode::kFormat);   // rhs > 2M+1
  EXPECT_ERROR("aag 2 1 0 0 1\n2\n4 2\n", ErrorCode::kFormat);     // short AND line
  EXPECT_ERROR("aag 2 1 0 0 1\n2\n4 2 2 2\n", ErrorCode::kFormat); // long AND line
  EXPECT_ERROR("aag 3 2 0 1 1\n2\n4\n6\n6 2", ErrorCode::kFormat); // truncated
  EXPECT_ERROR("aag 1 2 0 0 0\n2\n2\n", ErrorCode::kFormat);       // I + A > M
  EXPECT_ERROR("aag 1 1 0 0 0\n2 \n", ErrorCode::kFormat);
  EXPECT_ERROR("aag 1 1 0 0 0\nx\n", ErrorCode::kFormat);

  // read_aiger propagates parse errors.
  CHECK_ERR(read_aiger("aag 1 0 1 0 0\n2 3\n"), ErrorCode::kUnsupported);

  // A failed write leaves the previous file whole and no temporary file behind.
  {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / std::format("aig_test_write_{}", ::getpid());
    fs::remove_all(dir);
    fs::create_directories(dir);
    const auto path = dir / "out.aig";
    auto small = parse_aiger("aag 3 2 0 1 1\n2\n4\n6\n6 2 4\n");
    CHECK_OK(small);
    if (!small) return finish("test_aiger");
    CHECK_OK(write_aiger_file(*small, path));
    auto before = read_aiger_file(path);
    CHECK_OK(before);
    Aig big = Aig::with_inputs(8);
    for (std::uint32_t k = 0; k < 1000; ++k)
      big.add_and(make_lit(1 + k % 8), make_lit(big.num_nodes() - 1, k & 1));
    big.add_po(make_lit(big.num_nodes() - 1));
    rlimit saved{};
    getrlimit(RLIMIT_FSIZE, &saved);
    auto* old_handler = std::signal(SIGXFSZ, SIG_IGN);
    rlimit tiny = saved;
    tiny.rlim_cur = 8;
    setrlimit(RLIMIT_FSIZE, &tiny);
    auto failed = write_aiger_file(big, path);
    setrlimit(RLIMIT_FSIZE, &saved);
    std::signal(SIGXFSZ, old_handler);
    CHECK_ERR(failed, ErrorCode::kIo);
    auto after = read_aiger_file(path);
    CHECK_OK(after);
    CHECK(before && after && *before == *after);
    CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator()) == 1);
    // Without the limit the same write replaces the file.
    CHECK_OK(write_aiger_file(big, path));
    auto replaced = read_aiger_file(path);
    CHECK(replaced && replaced->num_ands() > 0 && replaced->num_ands() != small->num_ands());
    // The replacement keeps the old file's mode.
    fs::permissions(path, fs::perms::owner_read | fs::perms::owner_write);
    CHECK_OK(write_aiger_file(*small, path));
    CHECK((fs::status(path).permissions() & fs::perms::mask) ==
          (fs::perms::owner_read | fs::perms::owner_write));
    // A symlink, dangling or not, is followed: its target is written and the link stays.
    const auto link = dir / "link.aig", linked = dir / "linked.aig";
    fs::create_symlink("linked.aig", link);
    CHECK_OK(write_aiger_file(*small, link));
    CHECK(fs::is_symlink(link) && fs::is_regular_file(linked));
    CHECK_OK(write_aiger_file(big, link));
    auto through = read_aiger_file(linked);
    CHECK(fs::is_symlink(link) && through && through->num_ands() == replaced->num_ands());
    CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator()) == 3);
    // A new file gets the umask mode; a long destination name still fits its temp name.
    const auto fresh = dir / (std::string(200, 'n') + ".aig");
    CHECK_OK(write_aiger_file(*small, fresh));
    const auto mask = ::umask(0);
    ::umask(mask);
    CHECK((fs::status(fresh).permissions() & fs::perms::mask) ==
          static_cast<fs::perms>(0666 & ~mask));
    fs::remove(fresh);
    // A pipe behind a magic link (/dev/fd/N, like /dev/stdout) is written in place.
    int fds[2];
    CHECK(::pipe(fds) == 0);
    CHECK_OK(write_aiger_file(*small, std::format("/dev/fd/{}", fds[1])));
    ::close(fds[1]);
    std::string piped(256, '\0');
    const auto got = ::read(fds[0], piped.data(), piped.size());
    ::close(fds[0]);
    piped.resize(got > 0 ? static_cast<std::size_t>(got) : 0);
    auto expected = write_aiger(*small);
    CHECK(expected && piped == *expected);
    fs::remove_all(dir);
  }
  return finish("test_aiger");
}
