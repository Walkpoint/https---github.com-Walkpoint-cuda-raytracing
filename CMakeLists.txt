cmake_minimum_required(VERSION 3.16)

project(RayTracingWithCUDA LANGUAGES CUDA CXX)

set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CXX_STANDARD 14)

find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)

include_directories(include)

add_executable(RTWC
    src/main.cu
    src/vec3.cuh
    src/math_utils.h
    src/ray.cuh
    src/camera.cuh
    src/sphere.cuh
    src/hitrecord.cuh
    src/collection.cuh
    src/material.cuh
    src/random.cuh
    src/aabb.cuh
    src/triangle.cuh
    src/bvh.cuh
)

target_compile_options(RTWC PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
)
