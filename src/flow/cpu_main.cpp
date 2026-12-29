#include <cstdio>
#include <string_view>

#include "entry.hpp"
int main(int argc, char** argv) {
  if (argc > 1 && std::string_view(argv[1]) == "run") return aig::run::command(argc - 2, argv + 2);
  std::fputs("CPU trial: only aig run is available; see aig run --help\n", stderr);
  return 1;
}
