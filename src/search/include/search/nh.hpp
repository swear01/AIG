// Streaming NH for the CPU search. Not a cryptographic hash.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace aig::search::detail {

struct Summary {
  using Word = std::uint64_t;
  using Digest = std::array<Word, 2>;
  std::array<std::array<Word, 4>, 2> sums{};
  Word flip = 0;

  // Pieces start at absolute word offset 'from' and contain a multiple of four words.
  void add(const Word* t, std::size_t from, std::size_t words);
  Digest digest() const;
};

}  // namespace aig::search::detail
