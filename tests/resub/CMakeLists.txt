aig_add_test(test_resub test_resub.cpp)
target_include_directories(test_resub PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../aig
                                              ${CMAKE_CURRENT_SOURCE_DIR}/../../src/resub)
target_link_libraries(test_resub PRIVATE aig_resub)
