# aig_resub: the resubstitution search the GPU resub runs per root (search_core.hpp).
add_library(aig_resub INTERFACE)
target_include_directories(aig_resub INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aig_resub INTERFACE aig_core)
