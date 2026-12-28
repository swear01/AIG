aig_add_test(search_test search_test.cpp)
target_link_libraries(search_test PRIVATE aig_search aig_rwr)
add_test(NAME search_cli_test
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/cli_test.sh $<TARGET_FILE:aig-search>
    ${PROJECT_SOURCE_DIR}/tests/fixtures/aiger)
