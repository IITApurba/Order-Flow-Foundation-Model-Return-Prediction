cmake_minimum_required(VERSION 3.16)
project(ofm CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(ofm
  cpp/src/kernels.cpp
  cpp/src/loader.cpp
  cpp/src/book.cpp
  cpp/src/model.cpp
  cpp/src/engine.cpp
  cpp/src/itch.cpp)
target_include_directories(ofm PUBLIC cpp/include)
target_compile_options(ofm PRIVATE -Wall -Wextra -Wpedantic)

# AVX2 + FMA on x86-64; other targets (e.g. Apple silicon) use the scalar path.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(ofm PUBLIC -mavx2 -mfma)
endif()

add_executable(ofm_replay cpp/src/main.cpp)
target_link_libraries(ofm_replay PRIVATE ofm)
