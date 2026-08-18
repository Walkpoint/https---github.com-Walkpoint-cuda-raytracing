#ifndef COLLECTION_H
#define COLLECTION_H

#include "sphere.cuh"
#include "triangle.cuh"

struct Collection
{
    Sphere *spheres;
    int sphereCount;
    Triangle *triangles;
    int triangleCount;
};

#endif