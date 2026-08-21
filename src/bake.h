#ifndef BAKE_H
#define BAKE_H

#ifndef __CUDACC__
#define __host__
#define __device__
#endif

#include <vector>
#include "vec3.cuh"
#include "material.cuh"
#include "scene.h"

struct bakeScene
{
    std::vector<vec3> positions;
    std::vector<uint32_t> indices;
    std::vector<int> triMaterial;
    std::vector<Material> materials;
};

bakeScene bake(const Scene &scene);

#endif