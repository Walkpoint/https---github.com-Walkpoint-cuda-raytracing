#ifndef BVH_GPU_H
#define BVH_GPU_H

#include "vec3.cuh"
#include "bvh.h"
#include "aabb.cuh"
#include "triangle.cuh"
#include "sphere.cuh"

struct bvhDeviceData
{
    bvhNode *nodes;
    int *orderPrims;
    Triangle *triangle;
    Sphere *spheres;
};

__device__ bool intersectBVH(const Ray &r, const bvhDeviceData &bvh, HitRecord &rec)
{
    if (bvh.nodes == nullptr)
        return false;

    float tMax = rec.t;

    int stack[64], sp = 0;
    stack[sp++] = 0;
    bool hitAny = false;

    while (sp)
    {
        int k = stack[--sp];
        const bvhNode &node = bvh.nodes[k];
        if (!node.bounds.hit(r, 0.001f, tMax))
            continue;
        if (node.lson == -1)
        {
            for (int i = node.startPrim; i < node.startPrim + node.countPrim; i++)
            {
                int idx = bvh.orderPrims[i];
                HitRecord tmp{};
                bool hit = (idx >= 0)
                               ? bvh.triangle[idx].hit(r, 0.001f, tMax, tmp)
                               : bvh.spheres[-1 - idx].hit(r, 0.001f, tMax, tmp);
                if (hit)
                {
                    rec = tmp;
                    tMax = tmp.t;
                    hitAny = true;
                }
            }
        }
        else
        {
            stack[sp++] = node.lson;
            stack[sp++] = node.rson;
        }
    }
    return hitAny;
}

#endif