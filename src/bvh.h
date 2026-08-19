#ifndef BVH_H
#define BVH_H

#include <vector>
#include "vec3.cuh"
#include "triangle.cuh" // 先于 aabb.cuh：aabb.cuh 的 getTriangleBound 依赖 Triangle 类型
#include "aabb.cuh"
#include "sphere.cuh"

struct primInfo
{
    aabb bound;
    vec3 centroid;
    int index; // >= 0：三角形下标；< 0：球体下标为 -1 - index
};

struct bvhNode
{
    aabb bounds;
    int lson = -1, rson = -1;
    int startPrim = 0;
    int countPrim = 0;
};

inline aabb merge(aabb boxA, aabb boxB)
{
    aabb res;
    for (int i = 0; i < 3; i++)
        res.boxMin.e[i] = fminf(boxA.boxMin.e[i], boxB.boxMin.e[i]);
    for (int i = 0; i < 3; i++)
        res.boxMax.e[i] = fmaxf(boxA.boxMax.e[i], boxB.boxMax.e[i]);
    return res;
}

class bvhTree
{
public:
    static bvhTree build(const std::vector<Triangle> &triangles,
                         const std::vector<Sphere> &spheres);

    bvhTree() = default;
    bvhTree(bvhTree &&) = default;
    bvhTree &operator=(bvhTree &&) = default;

    bvhTree(const bvhTree &) = delete;
    bvhTree &operator=(const bvhTree &) = delete;

    const std::vector<bvhNode> &getTree() const { return tree; }
    const std::vector<primInfo> &getPrims() const { return prims; }
    const std::vector<int> &getOrderPrims() const { return orderPrims; }

private:
    explicit bvhTree(const std::vector<Triangle> &triangles,
                     const std::vector<Sphere> &spheres);

    int addNode();
    void buildBVH(int k, int start, int end, int depth);

    std::vector<bvhNode> tree;
    std::vector<primInfo> prims;
    std::vector<int> orderPrims;
};

#endif