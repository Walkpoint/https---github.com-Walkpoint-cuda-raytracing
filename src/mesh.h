#ifndef MESH_H
#define MESH_H

#include <vector>
#include <cstdint>
#include "vec3.cuh"
#include "vec2.cuh"
#include "aabb.cuh"

struct Primitive
{
    uint32_t indexOffset = 0;
    uint32_t indexCount = 0;
    int32_t materialID = -1;
};

struct mesh
{
    std::vector<vec3> positions;
    std::vector<vec3> normals;
    std::vector<vec2> uvs;
    std::vector<Primitive> primitives;
    aabb localBounds;
};

#endif