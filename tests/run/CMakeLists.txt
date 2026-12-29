aig_add_test(run_policy_test policy_test.cpp)
target_link_libraries(run_policy_test PRIVATE aig_run)

aig_add_test(run_resources_test resources_test.cpp)
target_link_libraries(run_resources_test PRIVATE aig_run)

add_executable(run_summary_fixture summary_test.cpp)
target_link_libraries(run_summary_fixture PRIVATE aig_run aig_warnings)
add_test(NAME run_summary_test COMMAND ${CMAKE_COMMAND}
  -Dexe=$<TARGET_FILE:run_summary_fixture> -P ${CMAKE_CURRENT_SOURCE_DIR}/summary_test.cmake)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_test(NAME run_flow_test COMMAND ${CMAKE_COMMAND} -Dexe=$<TARGET_FILE:aig>
    -Dsource=${PROJECT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/flow_test.cmake)
endif()
aig_add_test(run_commands_test commands_test.cpp)
target_link_libraries(run_commands_test PRIVATE aig_run)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_test(NAME run_search_launch_failure
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/search_launch_failure.sh $<TARGET_FILE:aig>
      ${PROJECT_SOURCE_DIR}/tests/fixtures/aiger/and2.aig)
  set_tests_properties(run_search_launch_failure PROPERTIES TIMEOUT 10)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  foreach(kind IN ITEMS proof unknown)
    add_test(NAME run_wide_${kind} COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/wide_test.sh
      $<TARGET_FILE:aig> ${kind})
    set_tests_properties(run_wide_${kind} PROPERTIES TIMEOUT 90)
  endforeach()
  set_tests_properties(run_wide_proof PROPERTIES SKIP_RETURN_CODE 77 LABELS cec)
endif()

if(TARGET aig_flow)
  set(fixture ${PROJECT_SOURCE_DIR}/tests/fixtures/aiger/shared_dup.aig)
  add_test(NAME run_no_gpu COMMAND ${CMAKE_COMMAND} -Dexe=$<TARGET_FILE:aig>
    -Dfixture=${fixture} -P ${CMAKE_CURRENT_SOURCE_DIR}/gpu_flow_test.cmake)
  if(TARGET cuda_device_probe)
    add_test(NAME run_gpu COMMAND bash -c [=["$1" || exit $?; shift; exec "$@"]=] _
      $<TARGET_FILE:cuda_device_probe> ${CMAKE_COMMAND} -Dexe=$<TARGET_FILE:aig>
      -Dfixture=${fixture} -Dgpu=ON -P ${CMAKE_CURRENT_SOURCE_DIR}/gpu_flow_test.cmake)
    set_tests_properties(run_gpu PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME run_wide_gpu COMMAND bash -c [=["$1" || exit $?; shift; exec "$@"]=] _
      $<TARGET_FILE:cuda_device_probe> bash ${CMAKE_CURRENT_SOURCE_DIR}/wide_test.sh $<TARGET_FILE:aig> gpu)
    set_tests_properties(run_wide_gpu PROPERTIES SKIP_RETURN_CODE 77 LABELS cec TIMEOUT 120)
  endif()
  aig_add_test(run_team_test team_test.cpp)
  target_link_libraries(run_team_test PRIVATE aig_flow aig_search aig_resub)
  aig_add_test(run_watchdog_test watchdog_test.cpp)
  target_link_libraries(run_watchdog_test PRIVATE aig_flow aig_search aig_resub)
  set_tests_properties(run_watchdog_test PROPERTIES TIMEOUT 15)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(run_without_landlock no_landlock.cpp)
  target_link_libraries(run_without_landlock PRIVATE aig_warnings)
  add_test(NAME run_no_landlock COMMAND run_without_landlock ${CMAKE_COMMAND}
    -Dexe=$<TARGET_FILE:aig> -Dsource=${PROJECT_SOURCE_DIR} -Dmissing_landlock=ON
    -P ${CMAKE_CURRENT_SOURCE_DIR}/flow_test.cmake)
endif()
