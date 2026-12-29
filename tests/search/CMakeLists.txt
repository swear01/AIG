aig_add_test(wide_balance_test wide_balance.cpp)
target_link_libraries(wide_balance_test PRIVATE aig_cpu)
set_tests_properties(wide_balance_test PROPERTIES TIMEOUT 15)

aig_add_test(interrupt_test interrupt_test.cpp)
target_link_libraries(interrupt_test PRIVATE aig_search)

aig_add_test(search_test search_test.cpp)
target_link_libraries(search_test PRIVATE aig_search aig_rwr)
aig_add_test(search_reference_test reference_test.cpp)
target_link_libraries(search_reference_test PRIVATE aig_search)
add_test(NAME search_cli_test
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/cli_test.sh $<TARGET_FILE:aig-search>
    ${PROJECT_SOURCE_DIR}/tests/fixtures/aiger)
add_test(NAME search_launch_failure
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/launch_failure.sh $<TARGET_FILE:aig-search>
    ${PROJECT_SOURCE_DIR}/tests/fixtures/aiger)
set_tests_properties(search_launch_failure PROPERTIES TIMEOUT 10)

# Route verification through a fault injector in this copy of the driver only.
aig_add_test(search_recovery_test recovery_test.cpp ${PROJECT_SOURCE_DIR}/src/search/search.cpp)
target_compile_definitions(search_recovery_test PRIVATE computes=check_with_fault)
target_link_libraries(search_recovery_test PRIVATE aig_search)

# By hand: cmake --build BUILD --target search_stress && BUILD/tests/search/search_stress 1000
add_executable(search_stress EXCLUDE_FROM_ALL stress.cpp)
target_link_libraries(search_stress PRIVATE aig_search aig_warnings)

aig_add_test(search_front_test front_test.cpp)
target_link_libraries(search_front_test PRIVATE aig_search)

aig_add_test(search_workspace_test workspace_test.cpp)
target_link_libraries(search_workspace_test PRIVATE aig_search)

aig_add_test(search_memory_test memory_test.cpp)
target_link_libraries(search_memory_test PRIVATE aig_search aig_run)

# Count explicit huge-page requests, not kernel-dependent page faults or timings.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  aig_add_test(search_pages_test pages_test.cpp)
  target_link_libraries(search_pages_test PRIVATE aig_search)
  target_link_options(search_pages_test PRIVATE -Wl,--wrap=madvise)
endif()
