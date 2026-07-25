#ifndef HITRECORD_H
#define HITRECORD_H

#include "vec3.cuh"

struct HitRecord
{
    point3 point;
    vec3   normal;
    float  t;
    color  albedo;
};

#endif