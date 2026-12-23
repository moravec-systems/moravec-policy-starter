# Moravec controller starter (moravec.controller/v1).
#
#   cmake -S . -B build && cmake --build build && ctest --test-dir build
#
# builds build/libsmooth_joint_position.so (the path `library` names in
# moravec-controller.yaml) and the host tests. `moravec controller build` runs the
# same CMake project and passes -DMORAVEC_CONTROLLER_INCLUDE_DIR=<the ABI headers
# bundled with the CLI>; without it, the copy in third_party/ is used.
#
# Stations load Linux x86_64 shared libraries. On macOS the same project builds a
# Mach-O library for the tests only; see scripts/build-linux.sh for the artifact.
cmake_minimum_required(VERSION 3.20)
project(moravec_controller_starter LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Export only what MV_EXPORT marks: the station looks up mv_* symbols and nothing else.
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(MORAVEC_CONTROLLER_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/moravec/include"
    CACHE PATH "Directory containing moravec_controller.h and moravec_params.hpp")
if(NOT EXISTS "${MORAVEC_CONTROLLER_INCLUDE_DIR}/moravec_controller.h")
  message(FATAL_ERROR "moravec_controller.h not found in MORAVEC_CONTROLLER_INCLUDE_DIR (${MORAVEC_CONTROLLER_INCLUDE_DIR})")
endif()

option(MORAVEC_BUILD_TESTS "Build the host tests" ON)
option(MORAVEC_WERROR "Treat compiler warnings as errors" OFF)
option(MORAVEC_STATIC_LIBSTDCXX "Linux: link libstdc++ statically so the library does not depend on the station's C++ runtime version" ON)

add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
if(MORAVEC_WERROR)
  add_compile_options(-Werror)
endif()

# The controller. Rename it here, in `library:` in moravec-controller.yaml, and in
# tests/CMakeLists.txt. MODULE = a library loaded with dlopen, never linked against.
add_library(smooth_joint_position MODULE src/smooth_joint_position.cpp)
target_include_directories(smooth_joint_position PRIVATE ${MORAVEC_CONTROLLER_INCLUDE_DIR})
set_target_properties(smooth_joint_position PROPERTIES
  PREFIX "lib"
  SUFFIX ".so"  # on every platform, so the manifest path is the same everywhere
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Fail at link time, not at load time on the station, if a symbol is missing;
  # export mv_* only (see src/exports.map).
  target_link_options(smooth_joint_position PRIVATE -Wl,--no-undefined
                      -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/exports.map)
  set_property(TARGET smooth_joint_position APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/exports.map)
  if(MORAVEC_STATIC_LIBSTDCXX)
    target_link_options(smooth_joint_position PRIVATE -static-libstdc++ -static-libgcc)
  endif()
endif()

if(MORAVEC_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
