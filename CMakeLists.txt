cmake_minimum_required(VERSION 3.24)
project(attendance_modules LANGUAGES C CXX)
# Compatibility entry point for the existing Windows tracker build.
# SG-1 is a separate Python package and is never linked into SG-4.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
include(CTest)
add_subdirectory(modules/sg4_tracking)
