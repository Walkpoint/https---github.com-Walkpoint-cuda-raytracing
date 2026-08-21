#ifndef MATH_UTILS_H
#define MATH_UTILS_H

#include <cmath>
#include "vec3.cuh"

constexpr float pi = 3.1415926535897932385f;

__host__ __device__ inline float degrees_to_radians(float degress)
{
    return degress * pi / 180;
}

#endif