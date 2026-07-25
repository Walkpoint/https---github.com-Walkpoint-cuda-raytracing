#ifndef HITRECORD_H
#define HITRECORD_H

#include "vec3.cuh"

struct Material;

struct HitRecord
{
    point3 point;
    vec3 normal;
    float t;
    const Material *hitMat;
};

#endif