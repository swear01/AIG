// Extracts the 4-input NPN table and the rewriting subgraphs from ABC.
// Shared by the generator and by the test that compares rwr_lib.inc with ABC.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace aig::rwr_gen {

struct Node {
  std::uint8_t lit0;
  std::uint8_t lit1;
};

struct Graph {
  std::vector<Node> nodes;  // same literal encoding as aig::rwr::Subgraph
  std::uint8_t root;
};

struct AbcLibrary {
  std::vector<std::uint8_t> cls;    // 65536, pMap
  std::vector<std::uint8_t> perm;   // 65536, pPerms
  std::vector<std::uint8_t> phase;  // 65536, pPhases
  std::vector<std::uint16_t> canon; // 65536, puCanons
  std::array<std::array<std::uint8_t, 4>, 24> perms4;  // Extra_Permutations(4)
  std::array<std::uint16_t, 222> class_truth;          // canonical truth per class
  std::array<std::vector<Graph>, 222> subgraphs;       // vClasses order
};

// Calls Extra_Truth4VarNPN, Rwr_ManLoadFromArray and Rwr_ManPreprocess.
AbcLibrary extract_abc_library();

}  // namespace aig::rwr_gen
