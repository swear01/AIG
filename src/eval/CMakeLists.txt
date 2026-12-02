# aig_eval: single-root rewrite candidate evaluation.
add_library(aig_eval STATIC candidate.cpp)
target_include_directories(aig_eval PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(aig_eval PUBLIC cxx_std_23)
target_link_libraries(aig_eval PUBLIC aig_core aig_analysis PRIVATE aig_rwr aig_warnings)
