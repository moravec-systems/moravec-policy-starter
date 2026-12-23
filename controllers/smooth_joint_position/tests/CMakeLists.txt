# Host tests: they load the built controller with dlopen, exactly as the station's
# controller host does, so they run on macOS and Linux alike.
set(CONTROLLER smooth_joint_position)

# Behaviour: a fake station feeds action chunks and checks the commands.
add_executable(controller_test controller_test.cpp)
target_include_directories(controller_test PRIVATE ${MORAVEC_CONTROLLER_INCLUDE_DIR})
target_link_libraries(controller_test PRIVATE ${CMAKE_DL_LIBS})
target_compile_definitions(controller_test PRIVATE CONTROLLER_LIBRARY="$<TARGET_FILE:${CONTROLLER}>")
add_dependencies(controller_test ${CONTROLLER})
add_test(NAME controller COMMAND controller_test)

# ABI: required symbols, mv_abi_version, debug output names.
add_executable(abi_check abi_check.cpp)
target_include_directories(abi_check PRIVATE ${MORAVEC_CONTROLLER_INCLUDE_DIR})
target_link_libraries(abi_check PRIVATE ${CMAKE_DL_LIBS})
add_dependencies(abi_check ${CONTROLLER})
add_test(NAME abi COMMAND abi_check $<TARGET_FILE:${CONTROLLER}>)

# Exports: nothing but mv_* symbols.
add_test(NAME exports
         COMMAND ${CMAKE_COMMAND} -DLIBRARY=$<TARGET_FILE:${CONTROLLER}> -DNM=${CMAKE_NM}
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/check_exports.cmake)
