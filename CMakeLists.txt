cmake_minimum_required(VERSION 3.28)

include(${CMAKE_CURRENT_LIST_DIR}/cmake/AigSelectCompiler.cmake)

project(AIG VERSION 0.1.0 LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(CTest)
include(AigToolchain)
include(AigDependencies)

# Module directories are owned by different work streams; each is added only
# once it exists so modules can land independently.
#   tools/gen_rwr_lib, src/rwr, tests/rwr -> aig_rwr
#   src/aig, tests/aig                    -> aig_core
#   src/cli                               -> aig_cli
foreach(_aig_dir IN ITEMS
    src/aig
    tools/gen_rwr_lib
    src/rwr
    src/analysis
    src/eval
    src/rewrite
    src/balance
    src/refactor
    src/resub
    src/cli)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${_aig_dir}/CMakeLists.txt)
    add_subdirectory(${_aig_dir})
  endif()
endforeach()

if(AIG_ENABLE_CUDA)
  add_subdirectory(src/gpu)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp AND TARGET aig_cli)
  add_executable(aig src/main.cpp)
  target_link_libraries(aig PRIVATE aig_cli aig_rewrite aig_refactor aig_resub aig_warnings)
  if(AIG_ENABLE_CUDA)
    target_link_libraries(aig PRIVATE aig_gpu)
    target_compile_definitions(aig PRIVATE AIG_ENABLE_CUDA)
  endif()
endif()

if(BUILD_TESTING)
  foreach(_aig_dir IN ITEMS tests tests/aig tests/rwr tests/cec tests/eval tests/analysis tests/rewrite tests/resub)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${_aig_dir}/CMakeLists.txt)
      add_subdirectory(${_aig_dir})
    endif()
  endforeach()
  if(AIG_ENABLE_CUDA)
    add_subdirectory(tests/gpu)
  endif()
endif()
