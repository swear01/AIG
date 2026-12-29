add_library(aig_cli
  command_loop.cpp
  graph_engine.cpp)
target_include_directories(aig_cli PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(aig_cli
  PUBLIC CLI11::CLI11 aig_core aig_refactor
  PRIVATE aig_run aig_warnings)

# Interactive sessions and the flow service use exactly the same GPU handlers.
add_library(aig_gpu_cli STATIC gpu_backend.cpp)
target_link_libraries(aig_gpu_cli PUBLIC aig_cli aig_gpu PRIVATE aig_warnings)
