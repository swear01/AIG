// Built only with -DAIG_BUILD_RWR_GEN=ON. Compares the committed library with
// what ABC computes at run time: class, permutation and phase of all 65536
// truth tables, the permutation table, class functions and every subgraph.
#include <cstdint>
#include <cstdio>

#include "abc_rwr_extract.hpp"
#include "rwr/rwr.hpp"

int main() {
  const aig::rwr_gen::AbcLibrary abc = aig::rwr_gen::extract_abc_library();
  int failures = 0;
  auto fail = [&](const char* what, int idx, long ours, long abc) {
    if (++failures <= 20)
      std::fprintf(stderr, "mismatch: %s at %d: ours %ld, ABC %ld\n", what, idx, ours, abc);
  };

  for (int t = 0; t < aig::rwr::kNumTruths; ++t) {
    const auto info = aig::rwr::npn_lookup(static_cast<std::uint16_t>(t));
    if (info.cls != abc.cls[t]) fail("class", t, info.cls, abc.cls[t]);
    if (info.perm != abc.perm[t]) fail("perm", t, info.perm, abc.perm[t]);
    if (info.phase != abc.phase[t]) fail("phase", t, info.phase, abc.phase[t]);
    // Representative via the canonical form: pMap is stale (0) for the 221
    // complements of representatives, puCanons is not.
    const auto canon_cls = aig::rwr::npn_lookup(abc.canon[t]).cls;
    if (aig::rwr::class_truth(canon_cls) != abc.canon[t]) fail("canonical truth", t, aig::rwr::class_truth(canon_cls), abc.canon[t]);
  }
  for (int k = 0; k < aig::rwr::kNumPerms; ++k)
    if (aig::rwr::permutation(static_cast<std::uint8_t>(k)) != abc.perms4[k]) fail("perms4", k, 0, 0);

  for (int c = 0; c < aig::rwr::kNumClasses; ++c) {
    const auto cls = static_cast<std::uint8_t>(c);
    if (aig::rwr::class_truth(cls) != abc.class_truth[c]) fail("class truth", c, aig::rwr::class_truth(cls), abc.class_truth[c]);
    const auto ours = aig::rwr::class_subgraphs(cls);
    const auto& theirs = abc.subgraphs[c];
    if (ours.size() != theirs.size()) {
      fail("subgraph count", c, static_cast<long>(ours.size()), static_cast<long>(theirs.size()));
      continue;
    }
    for (std::size_t k = 0; k < ours.size(); ++k) {
      bool same = ours[k].root == theirs[k].root && ours[k].nodes.size() == theirs[k].nodes.size();
      for (std::size_t j = 0; same && j < ours[k].nodes.size(); ++j)
        same = ours[k].nodes[j].lit0 == theirs[k].nodes[j].lit0 &&
               ours[k].nodes[j].lit1 == theirs[k].nodes[j].lit1;
      if (!same) fail("subgraph", c, static_cast<long>(k), static_cast<long>(k));
    }
  }

  if (failures) {
    std::fprintf(stderr, "%d mismatch(es) with ABC\n", failures);
    return 1;
  }
  std::puts("rwr_abc_match_test: OK");
  return 0;
}
