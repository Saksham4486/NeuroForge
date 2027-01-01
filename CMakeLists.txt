
cmake_minimum_required(VERSION 3.20)

project(NeuroForge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Main executable
add_executable(neuroforge
    cpp/src/main.cpp
)

target_include_directories(neuroforge PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
    "C:/Libraries/eigen-5.0.1"
)

# Enable testing
include(CTest)

if(BUILD_TESTING)
   add_executable(test_sequential
    tests/cpp/test_sequential.cpp
)

target_include_directories(test_sequential PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
    "C:/Libraries/eigen-5.0.1"
)

add_test(
    NAME SequentialTests
    COMMAND test_sequential
)
endif()
