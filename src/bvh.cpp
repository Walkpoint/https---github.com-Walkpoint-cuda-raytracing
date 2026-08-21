#define __host__
#define __device__

#include "bvh.h"

#include <algorithm>

namespace
{
    constexpr int MAX_PRIMS = 4;
    constexpr int MAX_DEPTH = 24;
}

bvhTree::bvhTree(const std::vector<vec3> &positions,
                 const std::vector<uint32_t> &indices)
{
    size_t numTris = indices.size() / 3;
    prims.reserve(numTris);

    for (size_t t = 0; t < numTris; t++)
    {
        vec3 v0 = positions[indices[t * 3 + 0]];
        vec3 v1 = positions[indices[t * 3 + 1]];
        vec3 v2 = positions[indices[t * 3 + 2]];
        aabb bound = merge(aabb(v0, v0), merge(aabb(v1, v1), aabb(v2, v2)));
        prims.push_back({bound, (v0 + v1 + v2) / 3.0f, (int)t});
    }
}

bvhTree bvhTree::build(const std::vector<vec3> &positions,
                       const std::vector<uint32_t> &indices)
{
    bvhTree t(positions, indices);
    t.orderPrims.reserve(t.prims.size());
    t.buildBVH(t.addNode(), 0, static_cast<int>(t.prims.size()), 0);
    return t;
}

int bvhTree::addNode()
{
    tree.push_back({});
    return static_cast<int>(tree.size() - 1);
}

void bvhTree::buildBVH(int k, int start, int end, int depth)
{
    for (int i = start; i < end; i++)
    {
        tree[k].bounds = merge(tree[k].bounds, prims[i].bound);
    }

    const int numPrims = end - start;
    if (numPrims <= MAX_PRIMS || depth >= MAX_DEPTH)
    {
        tree[k].startPrim = static_cast<int>(orderPrims.size());
        for (int i = start; i < end; i++)
            orderPrims.push_back(prims[i].index);
        tree[k].countPrim = numPrims;
        return;
    }

    vec3 extent = tree[k].bounds.boxMax - tree[k].bounds.boxMin;
    int axis;
    if (extent.x > extent.y && extent.x > extent.z)
        axis = 0;
    else if (extent.y > extent.z)
        axis = 1;
    else
        axis = 2;

    const size_t mid = start + (end - start) / 2;
    std::nth_element(prims.begin() + start,
                     prims.begin() + mid,
                     prims.begin() + end,
                     [axis](const primInfo &a, const primInfo &b)
                     {
                         return a.centroid.e[axis] < b.centroid.e[axis];
                     });

    tree[k].lson = addNode();
    tree[k].rson = addNode();

    buildBVH(tree[k].lson, start, static_cast<int>(mid), depth + 1);
    buildBVH(tree[k].rson, static_cast<int>(mid), end, depth + 1);
}
