# aig_refactor: the window and factoring headers the GPU refactor shares.
add_library(aig_refactor INTERFACE)
target_include_directories(aig_refactor INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aig_refactor INTERFACE aig_core)
