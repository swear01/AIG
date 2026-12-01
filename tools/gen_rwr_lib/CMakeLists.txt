# Generator for src/rwr/rwr_lib.inc. Off by default: the normal build uses the
# committed rwr_lib.inc and never downloads or links ABC.
option(AIG_BUILD_RWR_GEN
  "Build tools/gen_rwr_lib and the ABC comparison test (fetches and builds pinned ABC)" OFF)
if(NOT AIG_BUILD_RWR_GEN)
  return()
endif()

enable_language(C)
include(FetchContent)

# Pinned ABC commit (berkeley-abc/abc master, 2026-11-28). The rwr subgraph
# array and Extra_Truth4VarNPN are unchanged since 039f05cb, the commit
# CULS-fast 5cb8a9de uses. Override the checkout with
# -DFETCHCONTENT_SOURCE_DIR_AIG_ABC=<path> (it must be this commit).
set(AIG_ABC_COMMIT 4669be7aff551411bb05fe724389300818625205)
FetchContent_Declare(aig_abc
  GIT_REPOSITORY https://github.com/berkeley-abc/abc.git
  GIT_TAG ${AIG_ABC_COMMIT}
  EXCLUDE_FROM_ALL)
set(READLINE_FOUND FALSE)  # ABC: build without readline
set(ABC_SKIP_TESTS ON CACHE BOOL "Do not register ABC's own tests" FORCE)
FetchContent_MakeAvailable(aig_abc)

add_library(aig_rwr_abc STATIC abc_rwr_extract.cpp)
target_include_directories(aig_rwr_abc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# PRIVATE: libabc exports -std=c++17 and other flags that must not reach
# users of abc_rwr_extract.hpp.
target_link_libraries(aig_rwr_abc PRIVATE libabc)

add_executable(gen_rwr_lib gen_rwr_lib.cpp)
target_link_libraries(gen_rwr_lib PRIVATE aig_rwr_abc aig_warnings)

set(AIG_RWR_GEN_ARGS ${aig_abc_SOURCE_DIR}/copyright.txt ${AIG_ABC_COMMIT})
set(AIG_RWR_GEN_ARGS ${AIG_RWR_GEN_ARGS} PARENT_SCOPE)

# Regenerate the committed table: cmake --build <dir> --target rwr_lib_regen
add_custom_target(rwr_lib_regen
  COMMAND gen_rwr_lib ${AIG_RWR_GEN_ARGS} ${PROJECT_SOURCE_DIR}/src/rwr/rwr_lib.inc
  DEPENDS gen_rwr_lib
  COMMENT "Regenerating src/rwr/rwr_lib.inc from ABC ${AIG_ABC_COMMIT}"
  VERBATIM)
