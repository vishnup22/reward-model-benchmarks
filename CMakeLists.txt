cmake_minimum_required(VERSION 3.20)

project(RLHFast VERSION 0.1.0 LANGUAGES CXX)

option(RLHFAST_BUILD_PYTHON "Build Python bindings" OFF)
option(RLHFAST_BUILD_TESTS "Build C++ tests" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_subdirectory(cpp)
