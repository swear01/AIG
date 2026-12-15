add_library(aig_gpu STATIC analysis.cu input.cu cuts.cu evaluate.cu commit.cu followup.cu rewrite.cu
  balance.cu refactor.cu resub.cu fraig.cu sopbalance.cu sopbalance6.cu fraig_sat.cpp checkpoint.cu
  normalize.cu rewire.cu)
# The shared search uses the constexpr literal operations from aig/aig.hpp.
set_property(SOURCE resub.cu APPEND PROPERTY COMPILE_OPTIONS --expt-relaxed-constexpr)
target_include_directories(aig_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aig_gpu PUBLIC aig_analysis aig_eval aig_refactor aig_resub CUDA::cudart
  PRIVATE aig_rwr aig_citten aig_warnings)
# Keep four blocks resident per SM on Ada. A tighter register limit spills
# more of the pair search and reserves more global scratch per SM.
set_property(SOURCE resub.cu APPEND PROPERTY COMPILE_OPTIONS --maxrregcount=128)
