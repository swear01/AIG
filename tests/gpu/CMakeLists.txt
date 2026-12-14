aig_add_gpu_test(test_gpu_analysis test_gpu_analysis.cpp)
target_include_directories(test_gpu_analysis PRIVATE ../aig)
target_link_libraries(test_gpu_analysis PRIVATE aig_gpu)

aig_add_gpu_test(test_gpu_rewrite test_gpu_rewrite.cpp)
target_include_directories(test_gpu_rewrite PRIVATE ../aig ../../src/gpu)
target_link_libraries(test_gpu_rewrite PRIVATE aig_gpu aig_rwr)

aig_add_gpu_test(test_gpu_refactor test_gpu_refactor.cpp)
target_include_directories(test_gpu_refactor PRIVATE ../aig)
target_link_libraries(test_gpu_refactor PRIVATE aig_gpu)

aig_add_gpu_test(test_gpu_resub test_gpu_resub.cpp)
target_include_directories(test_gpu_resub PRIVATE ../aig)
target_link_libraries(test_gpu_resub PRIVATE aig_gpu)
target_compile_definitions(test_gpu_resub PRIVATE AIG_GPU_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")

aig_add_gpu_test(test_gpu_fraig test_gpu_fraig.cpp)
target_include_directories(test_gpu_fraig PRIVATE ../aig)
target_link_libraries(test_gpu_fraig PRIVATE aig_gpu)
target_compile_definitions(test_gpu_fraig PRIVATE AIG_GPU_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")

aig_add_gpu_test(test_gpu_sopbalance test_gpu_sopbalance.cpp)
target_include_directories(test_gpu_sopbalance PRIVATE ../aig)
target_link_libraries(test_gpu_sopbalance PRIVATE aig_gpu)

aig_add_gpu_test(test_gpu_selection test_gpu_selection.cu)
target_include_directories(test_gpu_selection PRIVATE ../aig ../../src/gpu)
target_link_libraries(test_gpu_selection PRIVATE aig_gpu aig_rwr)

aig_add_gpu_test(test_gpu_followup test_gpu_followup.cu)
target_include_directories(test_gpu_followup PRIVATE ../aig ../../src/gpu)
target_link_libraries(test_gpu_followup PRIVATE aig_gpu aig_rwr)

aig_add_gpu_test(test_gpu_followup_capacity test_gpu_followup_capacity.cpp)
target_include_directories(test_gpu_followup_capacity PRIVATE ../aig)
target_link_libraries(test_gpu_followup_capacity PRIVATE aig_gpu)
target_compile_definitions(test_gpu_followup_capacity PRIVATE
  AIG_GPU_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")

aig_add_gpu_test(test_alap_schedule test_alap_schedule.cu)
target_include_directories(test_alap_schedule PRIVATE ../aig ../../src/gpu)
target_link_libraries(test_alap_schedule PRIVATE aig_gpu)

aig_add_gpu_test(test_gpu_deep test_gpu_deep.cpp)
target_include_directories(test_gpu_deep PRIVATE ../aig ../../src/gpu)
target_link_libraries(test_gpu_deep PRIVATE aig_gpu aig_rwr)

# A public benchmark that is not part of the repository pins the gain of the follow-up
# rounds: one batch per pass leaves about 141,000 ANDs, ABC 136,538.
set(AIG_BENCH_DIR "$ENV{HOME}/aig-bench-real/in" CACHE PATH "Directory with the large benchmark AIGs")
if(EXISTS "${AIG_BENCH_DIR}/b19.aig")
  add_test(NAME gpu_followup_b19
           COMMAND test_gpu_deep --balance-rewrite "${AIG_BENCH_DIR}/b19.aig" 138 136600)
  set_tests_properties(gpu_followup_b19 PROPERTIES SKIP_RETURN_CODE 77)
endif()

aig_add_gpu_test(test_gpu_checkpoint test_gpu_checkpoint.cpp)
target_include_directories(test_gpu_checkpoint PRIVATE ../aig)
target_link_libraries(test_gpu_checkpoint PRIVATE aig_gpu)
if(EXISTS "${AIG_BENCH_DIR}/b19.aig")
  add_test(NAME gpu_checkpoint_b19 COMMAND test_gpu_checkpoint "${AIG_BENCH_DIR}/b19.aig" 138)
  set_tests_properties(gpu_checkpoint_b19 PROPERTIES SKIP_RETURN_CODE 77)
endif()

aig_add_gpu_test(test_gpu_cover test_gpu_cover.cpp)
target_include_directories(test_gpu_cover PRIVATE ../aig)
target_link_libraries(test_gpu_cover PRIVATE aig_gpu)

aig_add_test(test_capacity test_capacity.cpp)
target_include_directories(test_capacity PRIVATE ../../src/gpu/include)

aig_add_gpu_test(test_gpu_normalize test_gpu_normalize.cpp)
target_include_directories(test_gpu_normalize PRIVATE ../aig)
target_compile_definitions(test_gpu_normalize PRIVATE
  AIG_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../fixtures/aiger")
target_link_libraries(test_gpu_normalize PRIVATE aig_gpu)
if(EXISTS "${AIG_BENCH_DIR}/b19.aig")
  add_test(NAME gpu_normalize_b19 COMMAND test_gpu_normalize "${AIG_BENCH_DIR}/b19.aig")
  set_tests_properties(gpu_normalize_b19 PROPERTIES SKIP_RETURN_CODE 77)
endif()

aig_add_gpu_test(test_gpu_rewire test_gpu_rewire.cpp)
target_include_directories(test_gpu_rewire PRIVATE ../aig)
target_link_libraries(test_gpu_rewire PRIVATE aig_gpu)
