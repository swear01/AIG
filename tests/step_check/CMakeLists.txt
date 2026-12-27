aig_add_test(step_check_merge_test merge_test.cpp)
target_link_libraries(step_check_merge_test PRIVATE aig_step_check)
target_include_directories(step_check_merge_test PRIVATE ${PROJECT_SOURCE_DIR}/tests/aig)

# The scripts against a fake ABC (always runs) and against the real one (skipped without it).
foreach(_mode IN ITEMS fake real)
  add_test(NAME step_check_${_mode}_abc_test
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/step_check_test.sh ${_mode}
      $<TARGET_FILE_DIR:pair_slice> ${PROJECT_SOURCE_DIR}/tests/fixtures/aiger)
  set_tests_properties(step_check_${_mode}_abc_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
endforeach()
set_tests_properties(step_check_real_abc_test PROPERTIES LABELS cec)
