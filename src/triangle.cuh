#ifndef TRIANGLE_H
#define TRIANGLE_H

#include "vec3.cuh"
#include "ray.cuh"
#include "hitrecord.cuh"
#include "aabb.cuh"

struct Triangle
{
    point3   v0, v1, v2;
    Material mat;

    __host__ __device__ point3 centroid() const
    {
        return {(v0.x() + v1.x() + v2.x()) / 3.0f,
                (v0.y() + v1.y() + v2.y()) / 3.0f,
                (v0.z() + v1.z() + v2.z()) / 3.0f};
    }

    __host__ AABB bounds() const
    {
        AABB box;
        box.grow(v0);
        box.grow(v1);
        box.grow(v2);
        return box;
    }

    __device__ bool hit(const Ray &r, float tMin, float tMax, HitRecord &rec) const
    {
        vec3 e1 = v1 - v0;
        vec3 e2 = v2 - v0;
        vec3 h  = cross(r.direction(), e2);
        float a = dot(e1, h);

        if (fabsf(a) < 1e-8f) return false;

        float f = 1.0f / a;
        vec3 s = r.origin() - v0;
        float u = f * dot(s, h);

        if (u < 0.0f || u > 1.0f) return false;

        vec3 q = cross(s, e1);
        float v = f * dot(r.direction(), q);

        if (v < 0.0f || u + v > 1.0f) return false;

        float t = f * dot(e2, q);
        if (t < tMin || t > tMax) return false;

        rec.t = t;
        rec.point = r.at(t);
        vec3 faceNormal = unit_vec(cross(e1, e2));
        rec.frontFace = dot(r.direction(), faceNormal) < 0;
        rec.normal = rec.frontFace ? faceNormal : -faceNormal;
        rec.hitMat = &mat;
        return true;
    }
};

#endif
