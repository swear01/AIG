# Whole-graph CPU passes, independent of the search scheduler.
add_library(aig_cpu STATIC balance.cpp blend.cpp mapper.cpp rewriter.cpp structures.cpp sweep.cpp)
target_include_directories(aig_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aig_cpu PUBLIC aig_core aig_rwr PRIVATE aig_refactor aig_warnings)
option(AIG_SEARCH_NATIVE "Compile the CPU search and passes for this machine" ON)
if(AIG_SEARCH_NATIVE)
  target_compile_options(aig_cpu PRIVATE -march=native)
endif()
