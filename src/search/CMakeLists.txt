# aig_search: the CPU engine for small circuits. aig-search: its command line.
add_library(aig_search STATIC blend.cpp engine.cpp flows.cpp mapper.cpp remap.cpp rewriter.cpp
  search.cpp structures.cpp sweep.cpp)
target_include_directories(aig_search PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aig_search PUBLIC aig_cpu Threads::Threads
  PRIVATE aig_refactor aig_rwr aig_warnings)
if(AIG_SEARCH_NATIVE)
  target_compile_options(aig_search PRIVATE -march=native)
endif()
add_executable(aig-search main.cpp)
target_link_libraries(aig-search PRIVATE aig_search aig_warnings)
