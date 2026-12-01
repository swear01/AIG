aig_add_test(rwr_lib_test rwr_lib_test.cpp)
target_link_libraries(rwr_lib_test PRIVATE aig_rwr)

# Only with -DAIG_BUILD_RWR_GEN=ON: compare against ABC computed at run time,
# and check that the committed rwr_lib.inc is what the generator produces.
if(TARGET aig_rwr_abc)
  aig_add_test(rwr_abc_match_test rwr_abc_match_test.cpp)
  target_link_libraries(rwr_abc_match_test PRIVATE aig_rwr aig_rwr_abc)

  add_test(NAME rwr_lib_up_to_date
    COMMAND ${CMAKE_COMMAND}
      -DGEN=$<TARGET_FILE:gen_rwr_lib>
      "-DGEN_ARGS=${AIG_RWR_GEN_ARGS}"
      -DOUT=${CMAKE_CURRENT_BINARY_DIR}/rwr_lib.inc
      -DREF=${PROJECT_SOURCE_DIR}/src/rwr/rwr_lib.inc
      -P ${CMAKE_CURRENT_SOURCE_DIR}/check_up_to_date.cmake)
endif()
