#include "abc_rwr_extract.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "base/abc/abc.h"
#include "bool/dec/dec.h"
#include "misc/extra/extra.h"
#include "opt/rwr/rwr.h"

namespace aig::rwr_gen {
namespace {

[[noreturn]] void fail(const char* msg) {
  std::fprintf(stderr, "gen_rwr_lib: %s\n", msg);
  std::exit(1);
}

// Subgraph literal of a Dec edge: Dec node n (0..3 leaves, 4.. ANDs) becomes
// index n + 1, so index 0 stays free for the constant.
std::uint8_t edge_lit(Dec_Edge_t e) {
  const unsigned lit = 2u * (e.Node + 1u) + e.fCompl;
  if (lit > 255u) fail("subgraph too large for 8-bit literals");
  return static_cast<std::uint8_t>(lit);
}

Graph convert(Dec_Graph_t* g) {
  Graph out;
  if (Dec_GraphIsConst(g)) {
    out.root = static_cast<std::uint8_t>(g->eRoot.fCompl ? 0 : 1);  // const0 is !const1
    return out;
  }
  if (g->nLeaves != 4) fail("subgraph does not have 4 leaves");
  for (int i = g->nLeaves; i < g->nSize; ++i) {
    Dec_Node_t* n = Dec_GraphNode(g, i);
    out.nodes.push_back({edge_lit(n->eEdge0), edge_lit(n->eEdge1)});
  }
  out.root = edge_lit(g->eRoot);
  return out;
}

}  // namespace

AbcLibrary extract_abc_library() {
  AbcLibrary lib;
  unsigned short* canons = nullptr;
  char* phases = nullptr;
  char* perms = nullptr;
  unsigned char* map = nullptr;
  Extra_Truth4VarNPN(&canons, &phases, &perms, &map);

  // Same setup as Rwr_ManStart(0), without the global ABC frame.
  Rwr_Man_t* p = ABC_ALLOC(Rwr_Man_t, 1);
  std::memset(p, 0, sizeof(Rwr_Man_t));
  p->nFuncs = 1 << 16;
  p->puCanons = canons;
  p->pPhases = phases;
  p->pPerms = perms;
  p->pMap = map;
  p->pPractical = Rwr_ManGetPractical(p);
  p->pTable = ABC_ALLOC(Rwr_Node_t*, p->nFuncs);
  std::memset(p->pTable, 0, sizeof(Rwr_Node_t*) * p->nFuncs);
  p->pMmNode = Extra_MmFixedStart(sizeof(Rwr_Node_t));
  p->vForest = Vec_PtrAlloc(100);
  Rwr_ManAddVar(p, 0x0000, 0);
  Rwr_ManAddVar(p, 0xAAAA, 0);
  Rwr_ManAddVar(p, 0xCCCC, 0);
  Rwr_ManAddVar(p, 0xF0F0, 0);
  Rwr_ManAddVar(p, 0xFF00, 0);
  p->nClasses = 5;
  p->nTravIds = 1;
  p->pPerms4 = Extra_Permutations(4);
  p->vLevNums = Vec_IntAlloc(50);
  p->vFanins = Vec_PtrAlloc(50);
  p->vFaninsCur = Vec_PtrAlloc(50);
  p->vNodesTemp = Vec_PtrAlloc(50);
  Rwr_ManLoadFromArray(p, 0);
  Rwr_ManPreprocess(p);

  lib.cls.resize(1 << 16);
  lib.perm.resize(1 << 16);
  lib.phase.resize(1 << 16);
  lib.canon.resize(1 << 16);
  lib.class_truth.fill(0);
  std::array<bool, 222> seen{};
  for (int t = 0; t < (1 << 16); ++t) {
    if (map[t] >= 222) fail("class index out of range");
    if (perms[t] < 0 || perms[t] >= 24) fail("permutation index out of range");
    if (phases[t] < 0 || phases[t] >= 32) fail("phase out of range");
    lib.cls[t] = map[t];
    lib.perm[t] = static_cast<std::uint8_t>(perms[t]);
    lib.phase[t] = static_cast<std::uint8_t>(phases[t]);
    lib.canon[t] = canons[t];
    if (canons[t] == t) {  // class representative
      if (seen[map[t]]) fail("class with two canonical forms");
      seen[map[t]] = true;
      lib.class_truth[map[t]] = canons[t];
    }
  }
  for (bool s : seen)
    if (!s) fail("NPN class without representative");
  // Extra_Truth4VarNPN never writes pMap[~canon] for a representative canon,
  // so those 221 truth tables keep pMap = 0 (the constant class) while
  // puCanons, pPhases and pPerms are correct. ABC rewriting then finds no
  // subgraph for them. Accept exactly that pattern and nothing else.
  int stale = 0;
  for (int t = 0; t < (1 << 16); ++t) {
    if (map[t] == map[canons[t]]) continue;
    if (map[t] != 0 || canons[t] != (~t & 0xFFFF)) fail("unexpected class mismatch");
    ++stale;
  }
  if (stale != 221) fail("unexpected number of stale class entries");
  for (int k = 0; k < 24; ++k)
    for (int i = 0; i < 4; ++i)
      lib.perms4[k][i] = static_cast<std::uint8_t>(p->pPerms4[k][i]);

  if (Vec_VecSize(p->vClasses) != 222) fail("vClasses does not have 222 classes");
  for (int c = 0; c < 222; ++c) {
    Vec_Ptr_t* v = Vec_VecEntry(p->vClasses, c);
    for (int k = 0; k < Vec_PtrSize(v); ++k) {
      auto* node = static_cast<Rwr_Node_t*>(Vec_PtrEntry(v, k));
      lib.subgraphs[c].push_back(convert(reinterpret_cast<Dec_Graph_t*>(node->pNext)));
    }
  }

  Rwr_ManStop(p);
  ABC_FREE(canons);
  ABC_FREE(phases);
  ABC_FREE(perms);
  ABC_FREE(map);
  return lib;
}

}  // namespace aig::rwr_gen
