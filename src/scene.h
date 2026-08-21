#ifndef SCENE_H
#define SCENE_H

#ifndef __CUDACC__
#define __host__
#define __device__
#endif

#include <vector>
#include "vec3.cuh"
#include "material.cuh"
#include "transform.h"
#include "mesh.h"
#include "image.h"

struct sceneNode
{
    int32_t parent = -1;
    std::vector<int32_t> children;
    Transform local;
    int32_t meshID = -1;
};

struct Scene
{
    std::vector<sceneNode> nodes;
    std::vector<mesh> meshes;
    std::vector<Material> materials;
    std::vector<ImageData> textures; // 解码后的贴图（RGBA8），Material::xxxTex 索引这里
};

#endif