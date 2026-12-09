add_library(aig_gpu STATIC analysis.cu input.cu cuts.cu evaluate.cu commit.cu followup.cu rewrite.cu
  balance.cu refactor.cu resub.cu fraig.cu sopbalance.cu fraig_sat.cpp checkpoint.cu)
# The shared search uses the constexpr literal operations from aig/aig.hpp.
set_property(SOURCE resub.cu APPEND PROPERTY COMPILE_OPTIONS --expt-relaxed-constexpr)
target_include_directories(aig_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../resub)
target_link_libraries(aig_gpu PUBLIC aig_rewrite aig_refactor aig_resub CUDA::cudart
  PRIVATE aig_balance aig_rwr aig_citten aig_warnings)
# The resub root kernels compile to 108-120 registers when unbounded, which leaves four
# resident blocks per multiprocessor. At 80 six fit, and wide searches run faster.
set_property(SOURCE resub.cu APPEND PROPERTY COMPILE_OPTIONS --maxrregcount=80)
