#ifndef COLLECTION_H
#define COLLECTION_H

#include "sphere.cuh"
#include "triangle.cuh"
#include "bvh.cuh"

struct Collection
{
    Sphere    *spheres;
    int        sphereCount;
    Triangle  *tris;
    int        triCount;
    BVHNode   *bvh;
};

#endif