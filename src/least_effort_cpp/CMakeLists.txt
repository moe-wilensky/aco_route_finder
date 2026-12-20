cmake_minimum_required(VERSION 3.26)
project(least_effort LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Core library: no Python, no application settings, no cache paths.
add_library(least_effort_core STATIC src/terrain.cpp src/effort.cpp src/network.cpp src/search.cpp src/routing.cpp src/drive.cpp src/passable.cpp)
target_include_directories(least_effort_core PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(least_effort_core PUBLIC Threads::Threads)
target_compile_options(least_effort_core PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(least_effort_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The Python module is built by scikit-build-core (pip install ./src/least_effort_cpp).
if(SKBUILD)
  find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(least_effort_native bindings.cpp)
  target_link_libraries(least_effort_native PRIVATE least_effort_core)
  install(TARGETS least_effort_native LIBRARY DESTINATION .)
else()
  # Standalone build: cmake -S src/least_effort_cpp -B src/least_effort_cpp/build && cmake --build ...
  enable_testing()
  add_executable(least_effort_tests tests/test_core.cpp)
  target_link_libraries(least_effort_tests PRIVATE least_effort_core)
  target_compile_options(least_effort_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME core COMMAND least_effort_tests)
endif()
