#define __host__
#define __device__

#include "bvh.h"

#include <algorithm>

namespace
{
    constexpr int MAX_PRIMS = 4; 
    constexpr int MAX_DEPTH = 24;
}

bvhTree::bvhTree(const std::vector<Triangle> &triangles, const std::vector<Sphere> &spheres)
{
    prims.reserve(triangles.size() + spheres.size());
    // 三角形：index = 自身下标（>= 0）
    for (int i = 0; i < static_cast<int>(triangles.size()); i++)
    {
        const Triangle &tri = triangles[i];
        aabb bound = getTriangleBound(tri);
        vec3 centroid = (tri.v0 + tri.v1 + tri.v2) / 3.0f;
        prims.push_back({bound, centroid, i});
    }
    // 球体：index 编码为 -1 - i（< 0），遍历端据此区分图元类型
    for (int i = 0; i < static_cast<int>(spheres.size()); i++)
    {
        const Sphere &s = spheres[i];
        vec3 r(s.radius, s.radius, s.radius);
        prims.push_back({aabb(s.center - r, s.center + r), s.center, -1 - i});
    }
}

bvhTree bvhTree::build(const std::vector<Triangle> &triangles,
                       const std::vector<Sphere> &spheres)
{
    // 空输入直接返回空树：不建任何节点，遍历端用 tree.empty() 短路
    if (triangles.empty() && spheres.empty())
        return bvhTree();

    bvhTree t(triangles, spheres);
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
