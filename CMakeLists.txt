cmake_minimum_required(VERSION 3.16)

project(RayTracingWithCUDA LANGUAGES CUDA CXX)

find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(assimp CONFIG REQUIRED)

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
    src/triangle.cuh
    src/bvh.h
    src/bvh.cpp
)

target_link_libraries(RTWC assimp::assimp)


target_compile_options(RTWC PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
)
