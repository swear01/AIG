# Each test is a small C++ executable that returns non-zero on failure.
function(aig_add_test name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE aig_warnings)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

# A test that needs a CUDA device: without one it exits 77 before main and is reported as
# skipped (tests/support/require_cuda_device.cpp).
function(aig_require_device name)
  target_sources(${name} PRIVATE ${PROJECT_SOURCE_DIR}/tests/support/require_cuda_device.cpp)
  target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/tests/support)
  target_link_libraries(${name} PRIVATE CUDA::cudart)
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()
function(aig_add_gpu_test name)
  aig_add_test(${name} ${ARGN})
  aig_require_device(${name})
endfunction()

aig_add_test(toolchain_smoke toolchain/toolchain_smoke.cpp)
target_link_libraries(toolchain_smoke PRIVATE OpenMP::OpenMP_CXX)

if(AIG_CPU_ONLY)
  return()
endif()

# Exits 0 with a CUDA device and 77 without; tests outside C++ use it to skip.
add_executable(cuda_device_probe support/cuda_device_probe.cpp)
target_include_directories(cuda_device_probe PRIVATE support)
target_link_libraries(cuda_device_probe PRIVATE CUDA::cudart aig_warnings)

aig_add_gpu_test(cuda_smoke toolchain/cuda_smoke.cu)
set_target_properties(cuda_smoke PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

if(TARGET aig_cli)
  aig_add_test(command_loop_test cli/command_loop_test.cpp)
  target_link_libraries(command_loop_test PRIVATE aig_cli)
endif()

if(TARGET aig)
  # aig_test_process is defined in tests/cec.
  aig_add_test(refactor_test cli/refactor_test.cpp)
  target_compile_definitions(refactor_test PRIVATE AIG_EXECUTABLE="$<TARGET_FILE:aig>")
  target_link_libraries(refactor_test PRIVATE aig_core aig_test_process)
  aig_require_device(refactor_test)
  set_tests_properties(refactor_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

  aig_add_test(aig_binary_test cli/aig_binary_test.cpp)
  target_compile_definitions(aig_binary_test PRIVATE AIG_EXECUTABLE="$<TARGET_FILE:aig>"
    AIG_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/aiger")
  # Runs the device-free checks everywhere; skipped (77) after them without a device.
  target_include_directories(aig_binary_test PRIVATE support)
  target_link_libraries(aig_binary_test PRIVATE aig_test_process CUDA::cudart)
  set_tests_properties(aig_binary_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    SKIP_RETURN_CODE 77)

  # The wiki's Command-Help page is generated from every command's -h output.
  # Checks one command section, the alias note for b, that b has no own section, and that
  # the fraig section holds its option help (the script itself fails on an empty one).
  add_test(NAME wiki_command_help
    COMMAND bash -c "page=$(bash \"$0\" \"$1\") && grep -qx '## fraig' <<<\"$page\" && grep -qx '別名：`b`' <<<\"$page\" && ! grep -qx '## b' <<<\"$page\" && grep -qx '### cleanrs' <<<\"$page\" && grep -q '^Steps: resyn2rs; refactor; rewrite -z; balance' <<<\"$page\" && sed -n '/^## fraig$/,/^## /p' <<<\"$page\" | grep -q -- '-C UINT'"
      ${PROJECT_SOURCE_DIR}/tools/wiki/command-help.sh $<TARGET_FILE:aig>)
endif()

if(TARGET aig_cli)
  aig_add_test(graph_engine_test cli/graph_engine_test.cpp)
  target_compile_definitions(graph_engine_test PRIVATE
    AIG_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/aiger")
  target_link_libraries(graph_engine_test PRIVATE aig_cli)
  set_tests_properties(graph_engine_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

  # Same checks plus ABC CEC of read then write (aig_cec is defined in tests/cec); skipped
  # without ABC.
  aig_add_test(graph_engine_cec_test cli/graph_engine_test.cpp)
  target_compile_definitions(graph_engine_cec_test PRIVATE
    AIG_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/aiger" AIG_GRAPH_ENGINE_CEC=1)
  target_link_libraries(graph_engine_cec_test PRIVATE aig_cli aig_cec)
  set_tests_properties(graph_engine_cec_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    LABELS cec TIMEOUT 300 SKIP_RETURN_CODE 77)
endif()

# LLM flow-explorer driver (tools/explore): protocol, checkpoints, MCP server; no LLM needed.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME explore_driver_test
    COMMAND Python3::Interpreter -m unittest discover -s ${PROJECT_SOURCE_DIR}/tools/explore -p "test_*.py")
  if(TARGET aig)
    # The real-binary tests run only where the probe finds a CUDA device.
    set_tests_properties(explore_driver_test PROPERTIES ENVIRONMENT
      "AIG_BINARY=$<TARGET_FILE:aig>;AIG_CUDA_PROBE=$<TARGET_FILE:cuda_device_probe>")
  endif()
endif()

# The host-side runner loop, with stub gh and docker commands (ci/runner/README.md).
add_test(NAME runner_loop
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/ci/runner_test.sh ${PROJECT_SOURCE_DIR}/ci/runner/runner.sh)
# When the test step leaves a busy GPU to others.
add_test(NAME ci_test_step
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/ci/test_step_test.sh ${PROJECT_SOURCE_DIR}/ci/test.sh)
# Where CI runs, and the end of every Colab runtime (ci/dispatch/README.md).
if(Python3_Interpreter_FOUND)
  add_test(NAME ci_dispatcher
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/ci/dispatcher_test.py)
endif()

# The self-hosted runner's job-started hook rejects fork pull requests (ci/runner/README.md).
if(Python3_Interpreter_FOUND)
  add_test(NAME runner_job_started_hook
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/ci/job_started_test.sh
      ${PROJECT_SOURCE_DIR}/ci/runner/job-started.sh)
endif()
