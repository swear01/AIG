add_library(aig_core
  aig.cpp
  aiger.cpp
  canon.cpp)
target_include_directories(aig_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(aig_core PUBLIC cxx_std_23)
if(TARGET aig_warnings)
  target_link_libraries(aig_core PRIVATE aig_warnings)
endif()
