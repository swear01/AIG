add_library(aig_gpu STATIC analysis.cu cuts.cu evaluate.cu commit.cu rewrite.cu balance.cu refactor.cu)
target_include_directories(aig_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aig_gpu PUBLIC aig_rewrite aig_refactor CUDA::cudart
  PRIVATE aig_balance aig_rwr aig_warnings)
