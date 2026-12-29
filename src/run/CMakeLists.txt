add_library(aig_run STATIC policy.cpp resources.cpp)
target_include_directories(aig_run PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aig_run PRIVATE aig_warnings)
