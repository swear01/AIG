# Writes src/search/structures.inc to stdout. Not part of the default build:
#   cmake --build BUILD --target gen_structures && BUILD/tools/gen_structures/gen_structures
add_executable(gen_structures EXCLUDE_FROM_ALL gen_structures.cpp)
target_link_libraries(gen_structures PRIVATE aig_search aig_rwr aig_warnings)
