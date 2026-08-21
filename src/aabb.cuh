#ifndef AABB_H
#define AABB_H

#include "vec3.cuh"
#include "ray.cuh"
#include "cmath"

struct aabb
{
    vec3 boxMin;
    vec3 boxMax;

    __device__ __host__ bool hit(Ray r, float tMin, float tMax) const
    {
        float t_near = tMin;
        float t_far = tMax;

        const vec3 o = r.orig;
        const vec3 d = r.dir;

        if (fabsf(d.x) < 1e-8f)
        {
            if (o.x < boxMin.x || o.x > boxMax.x)
                return false;
        }
        else
        {
            float invD = 1.0f / d.x;
            float t0 = (boxMin.x - o.x) * invD;
            float t1 = (boxMax.x - o.x) * invD;
            if (t0 > t1)
            {
                float tmp = t0;
                t0 = t1;
                t1 = tmp;
            }
            t_near = fmaxf(t_near, t0);
            t_far = fminf(t_far, t1);
            if (t_near > t_far || t_far < 0.0f)
                return false;
        }

        if (fabsf(d.y) < 1e-8f)
        {
            if (o.y < boxMin.y || o.y > boxMax.y)
                return false;
        }
        else
        {
            float invD = 1.0f / d.y;
            float t0 = (boxMin.y - o.y) * invD;
            float t1 = (boxMax.y - o.y) * invD;
            if (t0 > t1)
            {
                float tmp = t0;
                t0 = t1;
                t1 = tmp;
            }
            t_near = fmaxf(t_near, t0);
            t_far = fminf(t_far, t1);
            if (t_near > t_far || t_far < 0.0f)
                return false;
        }

        if (fabsf(d.z) < 1e-8f)
        {
            if (o.z < boxMin.z || o.z > boxMax.z)
                return false;
        }
        else
        {
            float invD = 1.0f / d.z;
            float t0 = (boxMin.z - o.z) * invD;
            float t1 = (boxMax.z - o.z) * invD;
            if (t0 > t1)
            {
                float tmp = t0;
                t0 = t1;
                t1 = tmp;
            }
            t_near = fmaxf(t_near, t0);
            t_far = fminf(t_far, t1);
            if (t_near > t_far || t_far < 0.0f)
                return false;
        }

        return true;
    }

    __device__ __host__ aabb(float xmin, float xmax,
                             float ymin, float ymax,
                             float zmin, float zmax)
    {
        boxMin.x = fminf(xmin, xmax);
        boxMin.y = fminf(ymin, ymax);
        boxMin.z = fminf(zmin, zmax);
        boxMax.x = fmaxf(xmin, xmax);
        boxMax.y = fmaxf(ymin, ymax);
        boxMax.z = fmaxf(zmin, zmax);
    }

    __device__ __host__ aabb(vec3 boxMinIn, vec3 boxMaxIn)
        : boxMin(boxMinIn), boxMax(boxMaxIn) {}

    __device__ __host__ aabb()
    {
        boxMin = vec3(1e8f, 1e8f, 1e8f);
        boxMax = vec3(-1e8f, -1e8f, -1e8f);
    }
};

#endif