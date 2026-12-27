# Step-by-step equivalence checking of large graphs (README.md). Host only, no CUDA.
add_library(aig_step_check STATIC merge.cpp)
target_include_directories(aig_step_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(aig_step_check PUBLIC aig_core PRIVATE aig_warnings)
add_executable(pair_slice main.cpp)
target_link_libraries(pair_slice PRIVATE aig_step_check aig_warnings)
# The script runs the pair_slice next to it.
configure_file(step_check.sh step_check.sh COPYONLY)
