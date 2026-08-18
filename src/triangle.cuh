#ifndef TRIANGLE_H
#define TRIANGLE_H

#include "vec3.cuh"
#include "material.cuh"
#include "hitrecord.cuh"
#include "ray.cuh"
#include "cmath"

struct Triangle
{
    vec3 v0, v1, v2;
    vec3 E1, E2;
    vec3 n;
    Material mat;

    __host__ __device__ Triangle(vec3 v0, vec3 v1, vec3 v2, Material mat)
        : v0(v0), v1(v1), v2(v2), mat(mat)
    {
        E1 = v1 - v0;
        E2 = v2 - v0;
        n = unit_vec(cross(E1, E2));
    }

    __device__ bool hit(const Ray &r, float tMin, float tMax, HitRecord &rec) const
    {
        vec3 O = r.origin();
        vec3 T = O - v0;

        vec3 D = r.direction();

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
            rec.hitMat = &mat;
            rec.t = t;
            rec.point = r.at(t);
            rec.normal = n;
            return true;
        }

        return false;
    }
};

#endif