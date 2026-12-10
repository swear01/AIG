set(_aig_core_tests
  test_aig_core
  test_aiger
  test_aiger_fixtures
  test_canon
  test_dont_care)

foreach(_t IN LISTS _aig_core_tests)
  add_executable(${_t} ${_t}.cpp)
  target_link_libraries(${_t} PRIVATE aig_core)
  if(TARGET aig_warnings)
    target_link_libraries(${_t} PRIVATE aig_warnings)
  endif()
  target_compile_definitions(${_t} PRIVATE
    AIG_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../fixtures/aiger")
endforeach()

add_test(NAME aig.core COMMAND test_aig_core)
add_test(NAME aig.aiger COMMAND test_aiger)
# Our export of every fixture lands in fixtures_out/ for ABC `cec -n`.
add_test(NAME aig.aiger_fixtures
  COMMAND test_aiger_fixtures ${CMAKE_CURRENT_BINARY_DIR}/fixtures_out)
add_test(NAME aig.canon COMMAND test_canon)
add_test(NAME aig.dont_care COMMAND test_dont_care)
