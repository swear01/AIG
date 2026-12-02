add_executable(eval_test eval_test.cpp)
target_link_libraries(eval_test PRIVATE aig_eval aig_core aig_warnings)
target_include_directories(eval_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../aig)
add_test(NAME eval.candidate COMMAND eval_test)
