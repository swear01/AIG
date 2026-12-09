# Adds a conflict limit to CaDiCaL's small solver (src/citten.c), which has only a ticks
# limit: citten_set_conflict_limit(citten, n) ends the next solve call as unknown after n
# conflicts. Run by FetchContent in the CaDiCaL source directory; applying it twice is a no-op.
function(aig_patch file)
  file(READ ${file} text)
  if(text MATCHES "citten_set_conflict_limit")
    return()
  endif()
  math(EXPR last "${ARGC} - 1")
  foreach(i RANGE 1 ${last} 2)
    math(EXPR j "${i} + 1")
    set(from "${ARGV${i}}")
    set(to "${ARGV${j}}")
    string(FIND "${text}" "${from}" at)
    if(at EQUAL -1)
      message(FATAL_ERROR "PatchCitten: '${from}' not found in ${file}")
    endif()
    string(REPLACE "${from}" "${to}" text "${text}")
  endforeach()
  file(WRITE ${file} "${text}")
endfunction()

aig_patch(src/citten.h
  "void citten_set_ticks_limit (citten *, uint64_t);"
  "void citten_set_ticks_limit (citten *, uint64_t);\nvoid citten_set_conflict_limit (citten *, uint64_t);")
aig_patch(src/citten.c
  "struct kimits {\n  uint64_t ticks;\n};"
  "struct kimits {\n  uint64_t ticks;\n  uint64_t conflicts;\n};"
  "  citten->limits.ticks = UINT64_MAX;\n  citten->generator"
  "  citten->limits.ticks = UINT64_MAX;\n  citten->limits.conflicts = UINT64_MAX;\n  citten->generator"
  "  if (CITTEN_TICKS >= citten->limits.ticks) {"
  "  if (citten->statistics.citten_conflicts >= citten->limits.conflicts)\n    return -1;\n\n  if (CITTEN_TICKS >= citten->limits.ticks) {"
  "void citten_no_terminator (citten *citten) {"
  "void citten_set_conflict_limit (citten *citten, uint64_t delta) {\n  REQUIRE_INITIALIZED ();\n  const uint64_t current = citten->statistics.citten_conflicts;\n  citten->limits.conflicts =\n      UINT64_MAX - delta <= current ? UINT64_MAX : current + delta;\n}\n\nvoid citten_no_terminator (citten *citten) {")
