add_library(aig_balance STATIC balance.cpp)
target_include_directories(aig_balance PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aig_balance PUBLIC aig_analysis PRIVATE aig_warnings)
