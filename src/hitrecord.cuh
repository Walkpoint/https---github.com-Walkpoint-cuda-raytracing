#ifndef HITRECORD_H
#define HITRECORD_H

#include "vec3.cuh"

struct Material;

struct HitRecord
{
    point3 point;
    vec3 normal;
    float t;
    int hitMatID = -1; // 材质表下标；-1 表示未设置
};

#endif