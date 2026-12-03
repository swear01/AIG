add_library(aig_resub STATIC resub.cpp)
target_include_directories(aig_resub PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(aig_resub PUBLIC cxx_std_23)
target_link_libraries(aig_resub PUBLIC aig_rewrite PRIVATE aig_warnings)
