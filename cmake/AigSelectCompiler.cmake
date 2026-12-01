# Included before project(): pick GCC 16 when the user did not choose a
# compiler. The path is discovered on PATH; nothing is hard-coded.
if(NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
  find_program(AIG_GXX16 NAMES g++-16.2 g++-16 DOC "GCC 16 C++ compiler")
  if(AIG_GXX16)
    set(CMAKE_CXX_COMPILER "${AIG_GXX16}" CACHE FILEPATH "C++ compiler")
  endif()
endif()
