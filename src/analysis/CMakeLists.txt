# aig_analysis: fanout / level analysis and 4-input cut enumeration.
add_library(aig_analysis STATIC analysis.cpp cpu_executor.cpp)
target_include_directories(aig_analysis PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aig_analysis PUBLIC aig_core)
find_package(Threads REQUIRED)
target_link_libraries(aig_analysis PRIVATE aig_warnings Threads::Threads)
