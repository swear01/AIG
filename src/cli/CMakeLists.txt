add_library(aig_cli
  command_loop.cpp
  graph_engine.cpp)
target_include_directories(aig_cli PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(aig_cli
  PUBLIC CLI11::CLI11 aig_core aig_refactor
  PRIVATE aig_run aig_warnings)
