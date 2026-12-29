cmake_minimum_required(VERSION 3.28)

include(${CMAKE_CURRENT_LIST_DIR}/cmake/AigSelectCompiler.cmake)

project(AIG VERSION 0.2.0 LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
option(AIG_CPU_ONLY
  "Build the Linux CPU run trial, aig-search, tools/step_check, and the host libraries and tests; needs neither CUDA nor a download" OFF)
include(CTest)
include(AigToolchain)
if(NOT AIG_CPU_ONLY)
  include(AigDependencies)
endif()

# Module directories are owned by different work streams; each is added only
# once it exists so modules can land independently.
#   tools/gen_rwr_lib, src/rwr, tests/rwr -> aig_rwr
#   src/aig, tests/aig                    -> aig_core
#   src/search, tests/search              -> aig_search, aig-search (CPU only)
#   tools/gen_structures                  -> src/cpu/structures.inc
#   tools/step_check, tests/step_check    -> pair_slice, step_check.sh (host only)
#   src/cli                               -> aig_cli
set(_aig_modules
    src/aig
    tools/gen_rwr_lib
    src/rwr
    src/analysis
    src/eval
    src/refactor
    src/resub
    src/cpu
    src/search
    src/run
    tools/gen_structures
    tools/step_check)
set(_aig_tests tests/aig tests/rwr tests/analysis tests/resub tests/search tests/run tests/step_check)
if(NOT AIG_CPU_ONLY)
  list(APPEND _aig_modules src/gpu src/cli)
  list(APPEND _aig_tests tests/cec tests/gpu)
endif()
foreach(_aig_dir IN LISTS _aig_modules)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${_aig_dir}/CMakeLists.txt)
    add_subdirectory(${_aig_dir})
  endif()
endforeach()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp AND TARGET aig_cli)
  add_executable(aig src/main.cpp)
  target_link_libraries(aig PRIVATE aig_cli aig_gpu aig_warnings)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_subdirectory(src/flow)
  if(AIG_CPU_ONLY)
    add_executable(aig src/flow/cpu_main.cpp)
  else()
    target_compile_definitions(aig PRIVATE AIG_HAS_RUN)
  endif()
  target_link_libraries(aig PRIVATE aig_flow)
endif()

if(BUILD_TESTING)
  foreach(_aig_dir IN ITEMS tests ${_aig_tests})
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${_aig_dir}/CMakeLists.txt)
      add_subdirectory(${_aig_dir})
    endif()
  endforeach()
endif()
