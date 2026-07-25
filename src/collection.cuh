#ifndef COLLECTION_H
#define COLLECTION_H

#include "sphere.cuh"

struct Collection
{
    Sphere *spheres;
    int sphereCount;
};

#endif