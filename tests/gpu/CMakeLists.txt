aig_add_test(test_gpu_analysis test_gpu_analysis.cpp)
target_include_directories(test_gpu_analysis PRIVATE ../aig)
target_link_libraries(test_gpu_analysis PRIVATE aig_gpu)

aig_add_test(test_gpu_rewrite test_gpu_rewrite.cpp)
target_include_directories(test_gpu_rewrite PRIVATE ../aig ../../src/gpu)
target_link_libraries(test_gpu_rewrite PRIVATE aig_gpu aig_rwr)

aig_add_test(test_gpu_refactor test_gpu_refactor.cpp)
target_include_directories(test_gpu_refactor PRIVATE ../aig)
target_link_libraries(test_gpu_refactor PRIVATE aig_gpu)

aig_add_test(test_gpu_resub test_gpu_resub.cpp)
target_include_directories(test_gpu_resub PRIVATE ../aig)
target_link_libraries(test_gpu_resub PRIVATE aig_gpu)

aig_add_test(test_gpu_selection test_gpu_selection.cu)
target_include_directories(test_gpu_selection PRIVATE ../aig ../../src/gpu)
target_link_libraries(test_gpu_selection PRIVATE aig_gpu aig_rwr)

aig_add_test(test_alap_schedule test_alap_schedule.cu)
target_include_directories(test_alap_schedule PRIVATE ../aig ../../src/gpu)
target_link_libraries(test_alap_schedule PRIVATE aig_gpu)

aig_add_test(test_gpu_deep test_gpu_deep.cpp)
target_include_directories(test_gpu_deep PRIVATE ../aig ../../src/gpu)
target_link_libraries(test_gpu_deep PRIVATE aig_gpu aig_rwr)
