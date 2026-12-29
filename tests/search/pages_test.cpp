#include <sys/mman.h>

#include <cstddef>
#include <cstdio>

#include "search/engine.hpp"

static int requests;

extern "C" int __wrap_madvise(void*, std::size_t, int advice) {
  if (advice == MADV_HUGEPAGE) ++requests;
  return 0;
}

int main() {
  using namespace aig::search;
  for (unsigned inputs : {12u, 16u, 20u}) {
    requests = 0;
    Tables tables(table_words(inputs));
    for (unsigned i = 0; i <= inputs; ++i) tables.get();
    tables.resize_samples(kLeastSample);
    if ((inputs <= 16 && requests != 0) || (inputs == 20 && requests == 0)) {
      std::fprintf(stderr, "%u inputs: %d huge-page requests at startup\n", inputs, requests);
      return 1;
    }
  }
}
