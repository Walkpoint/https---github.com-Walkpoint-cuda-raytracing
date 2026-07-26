#ifndef TRIANGLE_H
#define TRIANGLE_H

#include "vec3.cuh"
#include "ray.cuh"
#include "material.cuh"
#include "hitrecord.cuh"

// 由于我不会线性代数 所以暂时由 ai 完成

struct Triangle
{
    point3 v0, v1, v2;
    vec3 n0, n1, n2;

    Material mat;
};

__device__ bool hit_triangle(const Ray &r, const Triangle &tri,
                             float tMin, float tMax, HitRecord &rec)
{
    // Möller–Trumbore
    vec3 e1 = tri.v1 - tri.v0;
    vec3 e2 = tri.v2 - tri.v0;
    vec3 h = cross(r.direction(), e2);
    float a = dot(e1, h);

    if (fabsf(a) < 1e-8f)
        return false;

    float f = 1.0f / a;
    vec3 s = r.origin() - tri.v0;
    float u = f * dot(s, h);

    if (u < 0.0f || u > 1.0f)
        return false;

    vec3 q = cross(s, e1);
    float v = f * dot(r.direction(), q);

    if (v < 0.0f || u + v > 1.0f)
        return false;

    float t = f * dot(e2, q);
    if (t < tMin || t > tMax)
        return false;

    rec.t = t;
    rec.point = r.at(t);
    rec.normal = unit_vec(cross(e1, e2));
    rec.frontFace = dot(r.direction(), rec.normal) < 0;
    if (!rec.frontFace)
        rec.normal = -rec.normal;
    rec.hitMat = &tri.mat;
    return true;
}

#endif
