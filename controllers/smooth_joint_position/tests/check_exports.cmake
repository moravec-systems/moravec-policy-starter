# Fails unless every symbol LIBRARY exports belongs to the controller ABI (mv_*).
# Hidden visibility plus MV_EXPORT should guarantee it; this catches a missing
# -fvisibility=hidden or a statically linked runtime leaking its symbols.
#
#   cmake -DLIBRARY=<path> -DNM=<nm> -P check_exports.cmake
if(APPLE)
  set(nm_args -g -U)   # external, defined
else()
  set(nm_args -D --defined-only)
endif()
execute_process(COMMAND ${NM} ${nm_args} ${LIBRARY} OUTPUT_VARIABLE out RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${NM} failed on ${LIBRARY}")
endif()
string(REPLACE "\n" ";" lines "${out}")
set(foreign "")
set(exported "")
foreach(line IN LISTS lines)
  # "<address> <type> <name>"; only code and data count.
  if(NOT line MATCHES "^[0-9a-fA-F]+ +([TDBRSVWiu]) +(.+)$")
    continue()
  endif()
  string(REGEX REPLACE "^_" "" symbol "${CMAKE_MATCH_2}")  # Mach-O prefixes an underscore
  if(symbol MATCHES "^(_init|_fini|_edata|_end|__bss_start|_mh_bundle_header)$")
    continue()  # linker-defined markers
  endif()
  list(APPEND exported ${symbol})
  if(NOT symbol MATCHES "^mv_")
    list(APPEND foreign ${symbol})
  endif()
endforeach()
if(foreign)
  message(FATAL_ERROR "${LIBRARY} exports symbols outside the controller ABI: ${foreign}")
endif()
if(NOT exported)
  message(FATAL_ERROR "${LIBRARY} exports no symbols")
endif()
list(JOIN exported " " exported)
message(STATUS "exports only the controller ABI: ${exported}")
