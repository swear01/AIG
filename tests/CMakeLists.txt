# Each test is a small C++ executable that returns non-zero on failure.
function(aig_add_test name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE aig_warnings)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

aig_add_test(toolchain_smoke toolchain/toolchain_smoke.cpp)
target_link_libraries(toolchain_smoke PRIVATE OpenMP::OpenMP_CXX)

if(AIG_ENABLE_CUDA)
  aig_add_test(cuda_smoke toolchain/cuda_smoke.cu)
  set_target_properties(cuda_smoke PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
endif()
