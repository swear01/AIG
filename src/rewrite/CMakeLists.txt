# aig_rewrite: selection, commit and the one-round rewrite pipeline.
add_library(aig_rewrite STATIC select.cpp commit.cpp rewrite.cpp)
target_include_directories(aig_rewrite PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(aig_rewrite PUBLIC cxx_std_23)
target_link_libraries(aig_rewrite PUBLIC aig_core aig_analysis aig_eval PRIVATE aig_warnings)
