cmake_minimum_required(VERSION 3.28)
string(RANDOM suffix)
set(dir "${CMAKE_CURRENT_BINARY_DIR}/device-${suffix}")
file(MAKE_DIRECTORY "${dir}")
file(WRITE "${dir}/flow.cpp" [=[
#include <aig/flow.hpp>
AIG_FLOW(gpu) {
  auto w = flow.worker(1);
  auto c = flow.starts().at(0);
  flow.keep(w.run(c, "rewrite; balance"));
}
]=])
file(WRITE "${dir}/fail.cpp" [=[
#include <aig/flow.hpp>
AIG_FLOW(fail) {
  auto w = flow.worker(1);
  auto c = flow.starts().at(0);
  flow.keep(w.run(c, "balance"));
  try { flow.keep(w.run(c, "resub -K 99")); } catch (...) {}
}
]=])
include("${CMAKE_CURRENT_LIST_DIR}/sandbox.cmake")
function(run expected cmd)
  string(RANDOM tag)
  execute_process(COMMAND "${exe}" run "${cmd}" ${sandbox_arg} "${fixture}" --out "${tag}" ${ARGN}
    WORKING_DIRECTORY "${dir}" RESULT_VARIABLE code ERROR_VARIABLE error TIMEOUT 45)
  if(expected STREQUAL "error")
    if(NOT code STREQUAL "1")
      message(FATAL_ERROR "expected failure: ${cmd} ${ARGN} returned ${code}")
    endif()
    if(cmd STREQUAL "fail.cpp")
      file(READ "${dir}/${tag}/summary.json" json)
      string(JSON device GET "${json}" device)
      string(JSON verified GET "${json}" results 0 verified)
      string(JSON received GET "${json}" settings received)
      if(NOT device STREQUAL "gpu" OR NOT verified OR NOT received EQUAL 1)
        message(FATAL_ERROR "lost verified result after GPU error: ${json}")
      endif()
    endif()
    return()
  endif()
  file(READ "${dir}/${tag}/summary.json" json)
  string(JSON device GET "${json}" device)
  string(JSON verified GET "${json}" results 0 verified)
  string(JSON received GET "${json}" settings received)
  if(expected STREQUAL "gpu")
    string(JSON service GET "${json}" settings gpu_service_cpu_seconds)
    if(NOT service GREATER 0)
      message(FATAL_ERROR "missing GPU service CPU usage: ${json}")
    endif()
  endif()
  if(NOT code STREQUAL "0" OR NOT device STREQUAL expected OR NOT verified OR NOT received)
    message(FATAL_ERROR "device mismatch or unverified: ${json} ${error}")
  endif()
endfunction()
if(gpu)
  run(gpu "rewrite; resub -K 8")
  run(gpu "restructure -K 4; fraig" --gpu)
  run(gpu "flow.cpp" --gpu)
  run(error "fail.cpp" --gpu)
  run(cpu "rewrite -C 8")
  run(error "rewrite -C 8" --gpu)
  run(error "rewrite; resub -K 99" --gpu)
else()
  set(ENV{CUDA_VISIBLE_DEVICES} "-1")
  run(error "rewrite" --gpu --cpu)
  run(error "search" --gpu)
  run(error "balance" --gpu)
  run(error "rewire")
  run(cpu "balance; rewrite")
  run(error "rewrite --max-depth 0" --cpu)
endif()
file(REMOVE_RECURSE "${dir}")
