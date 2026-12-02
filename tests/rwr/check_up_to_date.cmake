# Runs gen_rwr_lib into OUT and fails unless it matches the committed REF.
execute_process(COMMAND "${GEN}" ${GEN_ARGS} "${OUT}" RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "gen_rwr_lib failed: ${rc}")
endif()
execute_process(COMMAND ${CMAKE_COMMAND} -E compare_files "${OUT}" "${REF}" RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "committed rwr_lib.inc differs from generator output ${OUT}; run the rwr_lib_regen target")
endif()
