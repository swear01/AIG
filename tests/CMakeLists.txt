# Each test is a small C++ executable that returns non-zero on failure.
function(aig_add_test name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE aig_warnings)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

aig_add_test(toolchain_smoke toolchain/toolchain_smoke.cpp)
target_link_libraries(toolchain_smoke PRIVATE OpenMP::OpenMP_CXX)

if(AIG_ENABLE_CUDA)
  aig_add_test(cuda_smoke toolchain/cuda_smoke.cu)
  set_target_properties(cuda_smoke PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
endif()

if(TARGET aig_cli)
  aig_add_test(command_loop_test cli/command_loop_test.cpp)
  target_link_libraries(command_loop_test PRIVATE aig_cli)
endif()

if(TARGET aig)
  # aig_test_process is defined in tests/cec.
  aig_add_test(aig_binary_test cli/aig_binary_test.cpp)
  target_compile_definitions(aig_binary_test PRIVATE AIG_EXECUTABLE="$<TARGET_FILE:aig>"
    AIG_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/aiger")
  target_link_libraries(aig_binary_test PRIVATE aig_test_process)
  set_tests_properties(aig_binary_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
endif()

if(TARGET aig_cli)
  # aig_cec is defined in tests/cec (linked lazily).
  aig_add_test(graph_engine_test cli/graph_engine_test.cpp)
  target_compile_definitions(graph_engine_test PRIVATE
    AIG_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/aiger")
  target_link_libraries(graph_engine_test PRIVATE aig_cli aig_cec)
  set_tests_properties(graph_engine_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} TIMEOUT 300)
endif()
