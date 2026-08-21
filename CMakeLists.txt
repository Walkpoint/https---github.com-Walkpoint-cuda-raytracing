cmake_minimum_required(VERSION 3.16)

project(RayTracingWithCUDA LANGUAGES CUDA CXX C)

# 自动探测当前 GPU 计算能力，消除 CMP0104 警告
set(CMAKE_CUDA_ARCHITECTURES native)

find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(assimp CONFIG REQUIRED)
find_package(OpenGL REQUIRED)
find_package(CUDAToolkit REQUIRED)

include_directories(include)

add_executable(RTWC
    src/main.cu
    src/vec3.cuh
    src/math_utils.h
    src/ray.cuh
    src/camera.cuh
    src/hitrecord.cuh
    src/bvh.h
    src/bvh.cpp
    include/glad/glad.c
    include/glad/glad.h
    src/screen.h
    src/shader/shader.h
    src/shader/shader.cpp
    src/freecamera.h
    src/freecamera.cpp
    src/transform.h
    src/scene.h
    src/bake.h
    src/bake.cpp
    src/gltf_loader.h
    src/gltf_loader.cpp
    src/deviceBuffer.h
    src/image.h
    src/image.cpp
)

target_link_libraries(RTWC PRIVATE assimp::assimp glfw OpenGL::GL CUDA::cudart)

# CUDAToolkit_INCLUDE_DIRS 由 find_package(CUDAToolkit) 提供
target_include_directories(RTWC PRIVATE ${CUDAToolkit_INCLUDE_DIRS})

target_compile_options(RTWC PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
)

add_custom_command(TARGET RTWC POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    "${CMAKE_SOURCE_DIR}/shaders"
    "$<TARGET_FILE_DIR:RTWC>/shaders"
    COMMENT "Copying shaders folder to build directory..."
)
