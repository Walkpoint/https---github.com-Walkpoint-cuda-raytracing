#ifndef AABB_H
#define AABB_H

#include "vec3.cuh"

struct AABB
{
    point3 min, max;

    __host__ __device__ AABB() : min{1e30f, 1e30f, 1e30f}, max{-1e30f, -1e30f, -1e30f} {}

    __host__ __device__ AABB(const point3 &a, const point3 &b)
        : min{fminf(a.x(), b.x()), fminf(a.y(), b.y()), fminf(a.z(), b.z())},
          max{fmaxf(a.x(), b.x()), fmaxf(a.y(), b.y()), fmaxf(a.z(), b.z())} {}

    __host__ __device__ void grow(const point3 &p)
    {
        min = {fminf(min.x(), p.x()), fminf(min.y(), p.y()), fminf(min.z(), p.z())};
        max = {fmaxf(max.x(), p.x()), fmaxf(max.y(), p.y()), fmaxf(max.z(), p.z())};
    }

    __host__ __device__ AABB expand(const AABB &other) const
    {
        AABB result;
        result.min = {fminf(min.x(), other.min.x()), fminf(min.y(), other.min.y()), fminf(min.z(), other.min.z())};
        result.max = {fmaxf(max.x(), other.max.x()), fmaxf(max.y(), other.max.y()), fmaxf(max.z(), other.max.z())};
        return result;
    }

    __host__ __device__ int longest_axis() const
    {
        float dx = max.x() - min.x();
        float dy = max.y() - min.y();
        float dz = max.z() - min.z();
        if (dx >= dy && dx >= dz) return 0;
        if (dy >= dz) return 1;
        return 2;
    }

    // Slab 方法：射线与 AABB 求交
    __device__ bool hit(const Ray &r, float tMin, float tMax) const
    {
        for (int a = 0; a < 3; a++)
        {
            float invD = 1.0f / r.direction().e[a];
            float t0 = (min.e[a] - r.origin().e[a]) * invD;
            float t1 = (max.e[a] - r.origin().e[a]) * invD;
            if (invD < 0.0f) { float tmp = t0; t0 = t1; t1 = tmp; }

            tMin = fmaxf(t0, tMin);
            tMax = fminf(t1, tMax);
            if (tMax <= tMin) return false;
        }
        return true;
    }
};

#endif
