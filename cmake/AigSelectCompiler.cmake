# Included before project(): pick GCC 16 when the user did not choose a
# compiler. The path is discovered on PATH; nothing is hard-coded.
if(NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
  find_program(AIG_GXX16 NAMES g++-16.2 g++-16 DOC "GCC 16 C++ compiler")
  if(AIG_GXX16)
    message(STATUS "AIG: auto-selected C++ compiler ${AIG_GXX16} from PATH")
    set(CMAKE_CXX_COMPILER "${AIG_GXX16}" CACHE FILEPATH "C++ compiler")
  endif()
endif()
# The C compiler (CaDiCaL's small solver is C) comes from the same GCC, so the two do not
# bring different runtime libraries to the link.
if(NOT DEFINED CMAKE_C_COMPILER AND NOT DEFINED ENV{CC})
  find_program(AIG_GCC16 NAMES gcc-16.2 gcc-16 DOC "GCC 16 C compiler")
  if(AIG_GCC16)
    set(CMAKE_C_COMPILER "${AIG_GCC16}" CACHE FILEPATH "C compiler")
  endif()
endif()
