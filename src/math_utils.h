#ifndef MATH_UTILS_H
#define MATH_UTILS_H

#include <cmath>
#include "vec3.cuh"

constexpr float pi = 3.1415926535897932385f;

__host__ __device__ inline float degrees_to_radians(float degress)
{
    return degress * pi / 180;
}

// sRGB → 线性（贴图/颜色输入用：文件里是 sRGB，参与光照前要转回线性）
__host__ __device__ inline float srgb_decode(float c)
{
    c = fminf(fmaxf(c, 0.0f), 1.0f);
    return (c <= 0.04045f) ? c / 12.92f
                           : powf((c + 0.055f) / 1.055f, 2.4f);
}

// 线性 → sRGB（显示输出用，与 main.cu 里的一致，统一放这里）
__host__ __device__ inline float srgb_encode(float c)
{
    c = fminf(fmaxf(c, 0.0f), 1.0f);
    return (c <= 0.0031308f) ? 12.92f * c
                             : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

#endif