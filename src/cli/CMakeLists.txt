add_library(aig_cli
  command_loop.cpp
  stub_engine.cpp)
target_include_directories(aig_cli PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(aig_cli
  PUBLIC CLI11::CLI11
  PRIVATE aig_warnings)
