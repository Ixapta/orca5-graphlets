cmake_minimum_required(VERSION 3.20)
project(orca5_graphlets VERSION 0.1.0 LANGUAGES CXX)

option(ORCA5_BUILD_STATIC "Also build the static library" OFF)
option(ORCA5_BUILD_SANITIZER "Build the sanitizer driver" OFF)

get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT multi_config AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(warnings -Wall -Wextra -Wpedantic)
include(GNUInstallDirs)
find_package(Threads REQUIRED)
link_libraries(Threads::Threads)

# Compiled once for the baseline CPU; vector code has target attributes.
add_library(orca5_simd_obj OBJECT native/orca5_simd_engine.cpp)
set_target_properties(orca5_simd_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(orca5_simd_obj PRIVATE ${warnings})

add_library(orca5_simd SHARED $<TARGET_OBJECTS:orca5_simd_obj>)
install(TARGETS orca5_simd)
if(ORCA5_BUILD_STATIC)
  add_library(orca5_simd_static STATIC $<TARGET_OBJECTS:orca5_simd_obj>)
  install(TARGETS orca5_simd_static)
endif()
install(FILES native/orca5_simd_engine.hpp native/orca5_bitset_tile.hpp
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/orca5)

if(ORCA5_BUILD_SANITIZER)
  add_executable(orca5_sanitizer native/orca5_simd_engine.cpp native/orca5_sanitizer_driver.cpp)
  target_compile_options(orca5_sanitizer PRIVATE ${warnings} -fsanitize=address,undefined)
  target_link_options(orca5_sanitizer PRIVATE -fsanitize=address,undefined)
endif()
