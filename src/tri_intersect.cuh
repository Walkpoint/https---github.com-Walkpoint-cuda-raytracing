#ifndef TRI_INTERSECT_H
#define TRI_INTERSECT_H

#include "vec3.cuh"
#include "ray.cuh"
#include "hitrecord.cuh"

__device__ __host__ bool hitTriangle(const vec3 *pos,
                                     uint32_t i0, uint32_t i1, uint32_t i2,
                                     const Ray &r, float tMin, float tMax, HitRecord &rec)
{
    vec3 v0 = pos[i0], v1 = pos[i1], v2 = pos[i2];
    vec3 E1 = v1 - v0, E2 = v2 - v0, n = unit_vec(cross(E1, E2));

    vec3 O = r.orig, D = r.dir, T = O - v0;

    float detm = det(-D, E1, E2);
    if (std::fabs(detm) < 1e-8)
        return false;

    float dett = det(T, E1, E2);
    float detu = det(-D, T, E2);
    float detv = det(-D, E1, T);

    float t = dett / detm;
    float u = detu / detm;
    float v = detv / detm;

    if (u >= 0 && v >= 0 && u + v <= 1 && t > tMin && t < tMax)
    {
        rec.t = t;
        rec.point = r.at(t);
        rec.normal = n;
        return true;
    }

    return false;
}

#endif