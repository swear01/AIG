add_library(aig_gpu STATIC analysis.cu cuts.cu)
target_include_directories(aig_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aig_gpu PUBLIC aig_analysis CUDA::cudart PRIVATE aig_warnings)
