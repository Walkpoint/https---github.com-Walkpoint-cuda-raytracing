#ifndef RAY_H
#define RAY_H

#include "vec3.cuh"

class Ray
{
public:
    __host__ __device__ Ray(const point3 &origin, const vec3 &direction) : orig(origin), dir(direction), mediumIor(1.0f) {}
    __host__ __device__ Ray(const point3 &origin, const vec3 &direction, const float mediumIor) : orig(origin), dir(direction), mediumIor(mediumIor) {}

    __host__ __device__ const point3 &origin() const { return orig; }
    __host__ __device__ const vec3 &direction() const { return dir; }

    __host__ __device__ point3 at(float t) const
    {
        return orig + t * dir;
    }

    point3 orig;
    vec3 dir;
    float mediumIor;
};

#endif