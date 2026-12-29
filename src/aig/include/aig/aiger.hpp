// AIGER import and export.
//
// Reads binary `aig` and ASCII `aag`. Latches must be 0 and the AIGER 1.9
// header fields B, C, J, F (when present) must be 0. Symbol tables and
// comments are skipped; PIs and POs are matched by position only.
// Writes binary `aig` without symbols or comments.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

#include "aig/aig.hpp"

namespace aig {

struct ReadOptions {
  // Upper bound on the node count of the result (constant + PIs + ANDs).
  std::uint64_t max_nodes = kMaxNodeId;
};

// Parses AIGER bytes into a topological Aig without canonicalization.
// Node order follows the file: binary files and ASCII files whose AND lines
// are already topological keep the line order; other ASCII files are sorted
// with Kahn's algorithm, always taking the ready AND with the smallest file
// variable index. Cycles, undefined or doubly defined variables are errors.
Result<Aig> parse_aiger(std::string_view data, const ReadOptions& options = {});

// parse_aiger() on the contents of a file. The CLI reads this way and normalizes on the
// device (RewriteEngine::load).
Result<Aig> parse_aiger_file(const std::filesystem::path& path,
                             const ReadOptions& options = {});

// parse_aiger() followed by canonicalize(): the form every module sees. The host
// canonicalizer is the reference the tests hold the device normalization to.
Result<Aig> read_aiger(std::string_view data, const ReadOptions& options = {});
Result<Aig> read_aiger_file(const std::filesystem::path& path,
                            const ReadOptions& options = {});

// Binary AIGER bytes of a topological Aig (no symbols, no comment).
// AIGER variable i is node i, so a canonical Aig round-trips byte for byte.
Result<std::string> write_aiger(const Aig& g);
// Regular files are replaced by rename after a successful write and close.
// Like write_aiger_file, follows symlinks and writes pipes/devices in place.
Result<void> write_file_bytes(const std::filesystem::path& path, std::string_view data);
Result<void> write_aiger_file(const Aig& g, const std::filesystem::path& path);

}  // namespace aig
