cmake_minimum_required(VERSION 3.24)

project(MeshRefineCUDA VERSION 0.1.0 LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
    set_property(
        CACHE CMAKE_BUILD_TYPE
        PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel
    )
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(
        CMAKE_CUDA_ARCHITECTURES native
        CACHE STRING "CUDA architectures; use native or a semicolon-separated list"
    )
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)

add_executable(
    meshrefine_cuda_demo
    src/main.cpp
    src/cuda_demo.cu
)

target_include_directories(meshrefine_cuda_demo PRIVATE src)
target_link_libraries(meshrefine_cuda_demo PRIVATE CUDA::cudart)

target_compile_options(
    meshrefine_cuda_demo
    PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME meshrefine_cuda_smoke COMMAND meshrefine_cuda_demo)
endif()
