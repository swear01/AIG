add_executable(eval_test eval_test.cpp)
target_link_libraries(eval_test PRIVATE aig_eval aig_analysis aig_core aig_warnings)
target_include_directories(eval_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../aig)
add_test(NAME eval.candidate COMMAND eval_test)

# Timing tool for EPFL-sized graphs: eval_bench file.aig [repeats]
add_executable(eval_bench eval_bench.cpp)
target_link_libraries(eval_bench PRIVATE aig_eval aig_analysis aig_core aig_warnings)
