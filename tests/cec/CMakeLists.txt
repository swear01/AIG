# Test-support process runner, reused by the CLI tests.
add_library(aig_test_process STATIC ../support/process.cpp)
target_include_directories(aig_test_process PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../support)
target_link_libraries(aig_test_process PRIVATE aig_warnings)

# CEC wrapper. Other test directories link `aig_cec` and call
# aig::cec::check_equivalence(a, b); it fails when ABC is missing.
add_library(aig_cec STATIC cec.cpp)
target_include_directories(aig_cec PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(aig_cec PRIVATE AIG_ABC_EXECUTABLE="${ABC_EXECUTABLE}")
target_link_libraries(aig_cec PUBLIC aig_test_process PRIVATE aig_warnings)

# Verdict logic against a fake ABC: always runs, ABC not needed.
add_executable(fake_abc fake_abc.cpp)
add_executable(cec_wrapper_test cec_wrapper_test.cpp)
target_compile_definitions(cec_wrapper_test PRIVATE FAKE_ABC="$<TARGET_FILE:fake_abc>")
target_link_libraries(cec_wrapper_test PRIVATE aig_cec aig_warnings)
add_dependencies(cec_wrapper_test fake_abc)
add_test(NAME cec_wrapper COMMAND cec_wrapper_test)
set_tests_properties(cec_wrapper PROPERTIES TIMEOUT 60)

if(AIG_ENABLE_CEC_TESTS)
  add_executable(cec_self_test cec_self_test.cpp)
  target_compile_definitions(cec_self_test PRIVATE
    AIG_CEC_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
  target_link_libraries(cec_self_test PRIVATE aig_cec aig_warnings)
  add_test(NAME cec_self_test COMMAND cec_self_test WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(cec_self_test PROPERTIES LABELS cec TIMEOUT 600)
endif()
