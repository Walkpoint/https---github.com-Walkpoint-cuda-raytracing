#ifndef BVH_H
#define BVH_H

#include <vector>
#include <algorithm>
#include "aabb.cuh"
#include "triangle.cuh"

struct BVHNode
{
    AABB bounds;
    int leftFirst;
    int triCount;
};

// ── CPU 端 BVH 构建 ──────────────────────────────

inline AABB tri_bounds(const std::vector<Triangle> &tris, int start, int end)
{
    AABB box;
    for (int i = start; i < end; i++)
        box = box.expand(tris[i].bounds());
    return box;
}

inline int build_bvh(std::vector<BVHNode> &nodes, std::vector<Triangle> &tris,
                     int start, int end)
{
    BVHNode node;
    node.bounds = tri_bounds(tris, start, end);
    int count = end - start;

    if (count <= 4)
    {
        node.leftFirst = start;
        node.triCount  = count;
        nodes.push_back(node);
        return (int)nodes.size() - 1;
    }

    int axis = node.bounds.longest_axis();

    auto centroid_cmp = [axis](const Triangle &a, const Triangle &b) {
        return a.centroid().e[axis] < b.centroid().e[axis];
    };

    int mid = start + count / 2;
    std::nth_element(tris.begin() + start, tris.begin() + mid,
                     tris.begin() + end, centroid_cmp);

    node.triCount = 0;
    int idx = (int)nodes.size();
    nodes.push_back(node);

    build_bvh(nodes, tris, start, mid);
    build_bvh(nodes, tris, mid, end);

    nodes[idx].leftFirst = idx + 1;
    return idx;
}

// ── GPU 端 BVH 遍历 ──────────────────────────────

__device__ bool hit_bvh(const BVHNode *bvh, const Triangle *tris,
                        const Ray &r, float tMin, float tMax, HitRecord &rec)
{
    bool hitAnything = false;
    float closest = tMax;

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0)
    {
        int ni = stack[--sp];
        const BVHNode &node = bvh[ni];

        if (!node.bounds.hit(r, tMin, closest))
            continue;

        if (node.triCount > 0)
        {
            for (int i = 0; i < node.triCount; i++)
            {
                HitRecord tmpRec;
                if (tris[node.leftFirst + i].hit(r, tMin, closest, tmpRec))
                {
                    hitAnything = true;
                    closest = tmpRec.t;
                    rec = tmpRec;
                }
            }
        }
        else
        {
            stack[sp++] = node.leftFirst + 1;
            stack[sp++] = node.leftFirst;
        }
    }

    return hitAnything;
}

#endif
