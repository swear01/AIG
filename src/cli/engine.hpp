#pragma once
// Thin boundary between the command loop and the optimization engine.
// The command loop only parses commands and prints markers; everything that
// touches the AIG lives behind this interface.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>

namespace aig::cli {

template <class T = void>
using Result = std::expected<T, std::string>;

struct RewriteOptions {
  std::optional<std::uint32_t> max_depth;  // unset: max(depth at last read, current depth)
};

struct RewritePairOptions {
  std::optional<std::uint32_t> max_depth;
  std::optional<std::uint64_t> max_candidates;
};

struct Stats {
  std::uint64_t ands = 0;
  std::uint64_t depth = 0;
  std::uint64_t pis = 0;
  std::uint64_t pos = 0;
};

class Engine {
 public:
  virtual ~Engine() = default;

  virtual Result<> read(const std::filesystem::path& input) = 0;
  virtual Result<> rewrite(const RewriteOptions& options) = 0;
  virtual Result<> rewrite_pair(const RewritePairOptions& options) = 0;
  virtual Result<> run() = 0;
  virtual Result<Stats> stats() = 0;
  virtual Result<> write(const std::filesystem::path& output) = 0;
  // Called at end of script / EOF: execute work that is still pending.
  virtual Result<> finish() = 0;
};

// Placeholder until the aig_core graph is wired in: every graph command
// reports "not implemented"; finish() succeeds because nothing is pending.
class StubEngine final : public Engine {
 public:
  Result<> read(const std::filesystem::path& input) override;
  Result<> rewrite(const RewriteOptions& options) override;
  Result<> rewrite_pair(const RewritePairOptions& options) override;
  Result<> run() override;
  Result<Stats> stats() override;
  Result<> write(const std::filesystem::path& output) override;
  Result<> finish() override;
};

}  // namespace aig::cli
