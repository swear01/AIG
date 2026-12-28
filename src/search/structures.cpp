#include "search/structures.hpp"

#include <array>
#include <cstddef>

namespace aig::search {
namespace {

struct Record {
  std::uint16_t cls;
  std::uint32_t first;  // of kNodes
  std::uint8_t count, root;
};
using Node = rwr::SubgraphNode;

#include "structures.inc"

constexpr std::size_t kCount = std::size(kRecords);

constexpr std::array<rwr::Subgraph, kCount> kGraphs = [] {
  std::array<rwr::Subgraph, kCount> out{};
  for (std::size_t i = 0; i < kCount; ++i) {
    const Record& r = kRecords[i];
    out[i] = {std::span<const Node>(kNodes + r.first, r.count), r.root};
  }
  return out;
}();

// First structure of each class; the records are in the order of the classes.
constexpr std::array<std::uint16_t, rwr::kNumClasses + 1> kFirst = [] {
  std::array<std::uint16_t, rwr::kNumClasses + 1> out{};
  for (const Record& r : kRecords) ++out[r.cls + 1u];
  for (std::size_t c = 1; c < out.size(); ++c)
    out[c] = static_cast<std::uint16_t>(out[c] + out[c - 1]);
  return out;
}();

}  // namespace

std::span<const rwr::Subgraph> structures(std::uint8_t cls) noexcept {
  return std::span<const rwr::Subgraph>(kGraphs).subspan(kFirst[cls],
                                                         std::size_t{kFirst[cls + 1u]} - kFirst[cls]);
}

}  // namespace aig::search
