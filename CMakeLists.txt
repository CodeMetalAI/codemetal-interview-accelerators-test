cmake_minimum_required(VERSION 3.16)
project(HighPerformanceNMSPipeline CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Configure build paths to keep repository organized
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Setup cross-platform optimization compile variables
if(MSVC)
    add_compile_options(/O2 /W4 /permissive- /Oi)
else()
    # -march=native ensures the compiler leverages candidate machine's exact instruction set (AVX2, AVX-512, NEON)
    add_compile_options(-O3 -Wall -Wextra -march=native -ffast-math -g)
endif()

# Explicitly reference modular project include layout
include_directories(include)

# Compile primary binary target
add_executable(nms_pipeline_bench 
    src/main.cpp 
    src/dataset.cpp 
    src/nms_baseline.cpp
)
