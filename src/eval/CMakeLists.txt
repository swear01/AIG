# aig_eval: headers of the rewrite candidate and the factoring the GPU evaluation shares.
add_library(aig_eval INTERFACE)
target_include_directories(aig_eval INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aig_eval INTERFACE aig_core)
