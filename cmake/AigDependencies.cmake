include(FetchContent)

# CLI11 v2.7.2 (tag commit cbd58a3696887b34c70949aef21a71735a0c2ad5), header-only.
set(CLI11_PRECOMPILED OFF CACHE BOOL "" FORCE)
set(CLI11_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CLI11_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CLI11_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(CLI11_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(CLI11
  URL https://github.com/CLIUtils/CLI11/archive/refs/tags/v2.7.2.tar.gz
  URL_HASH SHA256=46eef3101da70852ec7af026e09d485ccee81813331c8c6052d39344443b83da
  DOWNLOAD_EXTRACT_TIMESTAMP ON
  SYSTEM)
FetchContent_MakeAvailable(CLI11)

# CaDiCaL 3.1.0 (MIT), the SAT solvers of the GPU fraig pass's CPU proof stage: its small
# solver citten (src/citten.c) for the pairs, and CaDiCaL itself for the heads of classes,
# whose cones can span most of a deep graph. cmake/PatchCitten.cmake adds a conflict limit to
# citten. The two command-line front ends are not built.
if(AIG_ENABLE_CUDA)
  enable_language(C)
  FetchContent_Declare(cadical
    URL https://github.com/arminbiere/cadical/archive/refs/tags/rel-3.1.0.tar.gz
    URL_HASH SHA256=187fb83106e8d7964f1d409ebf056f3853105c2a8ec32427472eff734c9ccb01
    PATCH_COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_LIST_DIR}/PatchCitten.cmake
    DOWNLOAD_EXTRACT_TIMESTAMP ON)
  FetchContent_MakeAvailable(cadical)
  # citterr.cpp: citten reports running out of memory as std::bad_alloc.
  file(GLOB aig_cadical_sources "${cadical_SOURCE_DIR}/src/*.cpp")
  if(NOT aig_cadical_sources)
    message(FATAL_ERROR "no CaDiCaL sources in ${cadical_SOURCE_DIR}/src")
  endif()
  list(REMOVE_ITEM aig_cadical_sources ${cadical_SOURCE_DIR}/src/cadical.cpp
                                       ${cadical_SOURCE_DIR}/src/mobical.cpp)
  add_library(aig_citten STATIC ${cadical_SOURCE_DIR}/src/citten.c ${aig_cadical_sources})
  # NDEBUG: the solvers' internal checks are not this project's tests. NBUILD: no generated
  # build.hpp; the version comes from the source.
  target_compile_definitions(aig_citten PRIVATE NDEBUG NBUILD)
  target_include_directories(aig_citten SYSTEM INTERFACE ${cadical_SOURCE_DIR}/src)
  set_target_properties(aig_citten PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
