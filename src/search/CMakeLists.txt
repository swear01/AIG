# CPU search engine for the built-in search flow.
add_library(aig_search STATIC engine.cpp front.cpp memory.cpp remap.cpp search.cpp workspace.cpp)
target_include_directories(aig_search PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aig_search PUBLIC aig_cpu Threads::Threads
  PRIVATE aig_resources aig_refactor aig_rwr aig_warnings)
if(AIG_SEARCH_NATIVE)
  target_compile_options(aig_search PRIVATE -march=native)
endif()
