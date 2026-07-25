#ifndef SPHERE_H
#define SPHERE_H

#include "vec3.cuh"
#include "ray.cuh"
#include "hitrecord.cuh"
#include "material.cuh"

struct Sphere
{
    point3 center;
    float radius;
    Material mat;

    __device__ bool hit(const Ray &r, float tMin, float tMax, HitRecord &rec) const
    {
        vec3 oc = r.origin() - center;
        float a = dot(r.direction(), r.direction());
        float b = dot(oc, r.direction());
        float c = dot(oc, oc) - radius * radius;
        float d = b * b - a * c;

        if (d < 0.0f)
            return false;

        float sqrtD = sqrtf(d);
        float t = (-b - sqrtD) / a;
        if (t <= tMin || t >= tMax)
        {
            t = (-b + sqrtD) / a;
            if (t <= tMin || t >= tMax)
                return false;
        }

        rec.t = t;
        rec.point = r.at(t);
        rec.normal = (rec.point - center) / radius;

        rec.frontFace = dot(r.direction(), rec.normal) < 0;
        if (!rec.frontFace)
            rec.normal = -rec.normal;

        rec.hitMat = &mat;

        return true;
    }
};

#endif