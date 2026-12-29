aig_add_test(run_policy_test policy_test.cpp)
target_link_libraries(run_policy_test PRIVATE aig_run)

aig_add_test(run_resources_test resources_test.cpp)
target_link_libraries(run_resources_test PRIVATE aig_run)

add_executable(run_summary_fixture summary_test.cpp)
target_link_libraries(run_summary_fixture PRIVATE aig_run aig_warnings)
add_test(NAME run_summary_test COMMAND ${CMAKE_COMMAND}
  -Dexe=$<TARGET_FILE:run_summary_fixture> -P ${CMAKE_CURRENT_SOURCE_DIR}/summary_test.cmake)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME run_flow_test COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/flow_test.py $<TARGET_FILE:aig>)
  endif()
endif()
aig_add_test(run_commands_test commands_test.cpp)
target_link_libraries(run_commands_test PRIVATE aig_run)
