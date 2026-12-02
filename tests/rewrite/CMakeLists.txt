foreach(_t IN ITEMS test_select test_commit test_rewrite)
  aig_add_test(${_t} ${_t}.cpp)
  target_link_libraries(${_t} PRIVATE aig_rewrite)
endforeach()
target_include_directories(test_rewrite PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../aig)

add_executable(rewrite_bench rewrite_bench.cpp)
target_link_libraries(rewrite_bench PRIVATE aig_rewrite)
