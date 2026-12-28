#include "search/structures.hpp"

#include <array>
#include <cstddef>
#include <string_view>

namespace aig::search {
namespace {

using Node = rwr::SubgraphNode;

// For each class its structures as words: a character for the output, then two for each gate.
// A character is '0' plus the literal.
#include "structures.inc"

template <class F>  // called with each class and word
constexpr void each_word(F f) {
  for (std::size_t c = 0; c < rwr::kNumClasses; ++c)
    for (std::string_view left = kText[c]; !left.empty();) {
      const std::size_t length = left.find(' ');
      f(c, left.substr(0, length));
      left.remove_prefix(length + 1);
    }
}

constexpr std::size_t kCount = [] {
  std::size_t n = 0;
  each_word([&](std::size_t, std::string_view) { ++n; });
  return n;
}();
constexpr std::size_t kNodeCount = [] {
  std::size_t n = 0;
  each_word([&](std::size_t, std::string_view word) { n += word.size() / 2; });
  return n;
}();
constexpr std::array<Node, kNodeCount> kNodes = [] {
  std::array<Node, kNodeCount> out{};
  std::size_t n = 0;
  each_word([&](std::size_t, std::string_view word) {
    for (std::size_t i = 1; i < word.size(); i += 2)
      out[n++] = {static_cast<std::uint8_t>(word[i] - '0'),
                  static_cast<std::uint8_t>(word[i + 1] - '0')};
  });
  return out;
}();
constexpr std::array<rwr::Subgraph, kCount> kGraphs = [] {
  std::array<rwr::Subgraph, kCount> out{};
  std::size_t n = 0, first = 0;
  each_word([&](std::size_t, std::string_view word) {
    const std::size_t gates = word.size() / 2;
    out[n++] = {std::span<const Node>(kNodes.data() + first, gates),
                static_cast<std::uint8_t>(word[0] - '0')};
    first += gates;
  });
  return out;
}();

// First structure of each class.
constexpr std::array<std::uint16_t, rwr::kNumClasses + 1> kFirst = [] {
  std::array<std::uint16_t, rwr::kNumClasses + 1> out{};
  each_word([&](std::size_t c, std::string_view) { ++out[c + 1]; });
  for (std::size_t c = 1; c < out.size(); ++c)
    out[c] = static_cast<std::uint16_t>(out[c] + out[c - 1]);
  return out;
}();

}  // namespace

std::span<const rwr::Subgraph> structures(std::uint8_t cls) noexcept {
  const std::size_t from = kFirst[cls], to = kFirst[cls + 1u];
  return std::span<const rwr::Subgraph>(kGraphs).subspan(from, to - from);
}

}  // namespace aig::search
