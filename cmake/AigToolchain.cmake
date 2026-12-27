# Toolchain checks that need an enabled language (after project()).

option(AIG_ALLOW_OTHER_COMPILER
  "Allow a compiler other than GCC >= 16.2 (CI fallback only; the project targets GCC 16.2)" OFF)

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
   OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS 16.2)
  set(_aig_msg "AIG targets GCC 16.2, found ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} (${CMAKE_CXX_COMPILER}). Install g++-16 or pass -DCMAKE_CXX_COMPILER=<g++-16>.")
  if(AIG_ALLOW_OTHER_COMPILER)
    message(WARNING "${_aig_msg} Continuing because AIG_ALLOW_OTHER_COMPILER=ON.")
  else()
    message(FATAL_ERROR "${_aig_msg}")
  endif()
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(Threads REQUIRED)

# Common warnings for project targets: link against aig_warnings.
add_library(aig_warnings INTERFACE)
target_compile_options(aig_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-Wall -Wextra -Wpedantic>)
option(AIG_WERROR "Treat warnings as errors in project targets" OFF)
if(AIG_WERROR)
  target_compile_options(aig_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
endif()

# ---- CUDA --------------------------------------------------------------------
# Every pass of `aig` runs on the GPU. AIG_CPU_ONLY builds the host-only tools
# (aig-search, tools/step_check) instead.
if(AIG_CPU_ONLY)
  message(STATUS "AIG: CPU only, building aig-search and tools/step_check without aig")
  return()
endif()
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
  find_program(AIG_NVCC NAMES nvcc
    HINTS ENV CUDA_HOME ENV CUDA_PATH
    PATH_SUFFIXES bin
    PATHS /usr/local/cuda-13.5 /usr/local/cuda
    DOC "nvcc from CUDA Toolkit 13.5")
  if(NOT AIG_NVCC)
    message(FATAL_ERROR "AIG needs nvcc from CUDA Toolkit 13.5 and it was not found on PATH, "
                        "CUDA_HOME, CUDA_PATH, /usr/local/cuda-13.5 or /usr/local/cuda. "
                        "Install the toolkit or set CUDACXX / -DCMAKE_CUDA_COMPILER.")
  endif()
  set(CMAKE_CUDA_COMPILER "${AIG_NVCC}" CACHE FILEPATH "CUDA compiler")
endif()
# nvcc must use the same GCC for host code.
if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
  set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "CUDA host compiler")
elseif(NOT CMAKE_CUDA_HOST_COMPILER STREQUAL CMAKE_CXX_COMPILER)
  message(FATAL_ERROR "CUDA host compiler (${CMAKE_CUDA_HOST_COMPILER}) differs from the C++ compiler (${CMAKE_CXX_COMPILER}); use a fresh build directory or matching compilers.")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures (default 89: RTX 4090)")
endif()
enable_language(CUDA)
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.5 OR CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.6)
  message(FATAL_ERROR "AIG targets CUDA Toolkit 13.5, found nvcc ${CMAKE_CUDA_COMPILER_VERSION} (${CMAKE_CUDA_COMPILER}).")
endif()
set(CMAKE_CUDA_STANDARD 23)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)
message(STATUS "AIG: CUDA ${CMAKE_CUDA_COMPILER_VERSION}, host ${CMAKE_CUDA_HOST_COMPILER}, arch ${CMAKE_CUDA_ARCHITECTURES}")
