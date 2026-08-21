#ifndef __CUDACC__
#define __host__
#define __device__
#endif

#include "bake.h"

static void appendMesh(const mesh &m, const mat4 &world, bakeScene &out)
{
    uint32_t base = (uint32_t)out.positions.size();
    for (const vec3 &v : m.positions)
        out.positions.push_back(world.transformPoint(v));
    for (uint32_t i : m.indices)
        out.indices.push_back(base + i);
    for (const Primitive &p : m.primitives)
        for (uint32_t t = 0; t < p.indexCount / 3; t++)
        {
            out.triMaterial.push_back(p.materialID);
        }
}

static void walk(const Scene &s, int32_t idx, const mat4 &parentWorld, bakeScene &out)
{
    mat4 world = parentWorld * s.nodes[idx].local.toMat4();
    if (s.nodes[idx].meshID >= 0)
        appendMesh(s.meshes[s.nodes[idx].meshID], world, out);
    for (int32_t c : s.nodes[idx].children)
        walk(s, c, world, out);
}

bakeScene bake(const Scene &scene)
{
    bakeScene out = {{}, {}, {}, scene.materials};
    walk(scene, 0, mat4(), out);
    return out;
}