foreach(_t IN ITEMS test_analysis test_cuts)
  aig_add_test(${_t} ${_t}.cpp)
  target_link_libraries(${_t} PRIVATE aig_analysis)
  target_include_directories(${_t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../aig)
endforeach()

# Timing tool for EPFL-sized graphs: cut_bench file.aig [repeats]
add_executable(cut_bench cut_bench.cpp)
target_link_libraries(cut_bench PRIVATE aig_analysis aig_warnings)
