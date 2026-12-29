add_library(aig_run STATIC policy.cpp resources.cpp summary.cpp)
target_include_directories(aig_run PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aig_run PUBLIC aig_core PRIVATE aig_warnings)
target_compile_definitions(aig_run PRIVATE AIG_RUN_VERSION="${PROJECT_VERSION}")
