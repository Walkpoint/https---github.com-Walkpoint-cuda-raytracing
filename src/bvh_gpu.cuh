#ifndef BVH_GPU_H
#define BVH_GPU_H

#include "vec3.cuh"
#include "bvh.h"
#include "aabb.cuh"
#include "tri_intersect.cuh"
#include "material.cuh"

struct bvhDeviceData
{
    bvhNode *nodes;
    int *orderPrims;
    const vec3 *positions;
    const uint32_t *indices;
    const int *triMaterial;
    const Material *materials;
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
                int t = bvh.orderPrims[i];
                HitRecord tmp{};
                if (hitTriangle(bvh.positions,
                                bvh.indices[t * 3 + 0], bvh.indices[t * 3 + 1], bvh.indices[t * 3 + 2],
                                r, 0.001f, tMax, tmp))

                {
                    tmp.hitMatID = bvh.triMaterial[t]; // 命中时把材质编号写进 rec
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
};

#endif