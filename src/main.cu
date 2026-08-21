#include <iostream>
#include <fstream>
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>

#include "vec3.cuh"
#include "math_utils.h"
#include "random.cuh"
#include "camera.cuh"
#include "material.cuh"
#include "scene.h"
#include "bake.h"
#include "bvh.h"
#include "bvh_gpu.cuh"

#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>

#define GLFW_INCLUDE_NONE // 阻止 GLFW 引入 gl.h
#include <GLFW/glfw3.h>
#include "glad/glad.h"
#include <cuda_gl_interop.h>

#include "shader/shader.h"
#include "screen.h"
#include "freecamera.h"

const int width = 1920, height = 1080;

vec3 *d_image;
uchar4 *h_rgba;

size_t pitch;

void save_ppm(const char *path, const uchar4 *rgba, int w, int h)
{
    std::vector<unsigned char> rgb(size_t(w) * h * 3);
    for (int i = 0; i < w * h; i++)
    {
        rgb[i * 3 + 0] = rgba[i].x;
        rgb[i * 3 + 1] = rgba[i].y;
        rgb[i * 3 + 2] = rgba[i].z;
    }

    std::ofstream out(path, std::ios::binary);
    if (!out)
    {
        std::cerr << "Failed to open " << path << '\n';
        return;
    }
    out << "P6\n"
        << w << ' ' << h << "\n255\n";
    out.write(reinterpret_cast<const char *>(rgb.data()), rgb.size());
    out.close();
    std::cout << "Saved " << path << '\n';
}

// 线性 HDR -> sRGB（标准 sRGB 传输函数，比 sqrt 更有层次）
__device__ inline float srgb_encode(float x)
{
    x = fminf(fmaxf(x, 0.0f), 1.0f);
    return (x <= 0.0031308f) ? 12.92f * x
                             : 1.055f * powf(x, 1.0f / 2.4f) - 0.055f;
}

__global__ void toRGBA(const vec3 *image, int w, int h, unsigned int spp, uchar4 *out)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;
    if (x >= w || y >= h)
        return;

    vec3 c = image[y * w + x] / float(spp); // 累积平均
    out[y * w + x] = make_uchar4(
        (unsigned char)(255.99f * srgb_encode(c.x)),
        (unsigned char)(255.99f * srgb_encode(c.y)),
        (unsigned char)(255.99f * srgb_encode(c.z)),
        255);
}

__device__ vec3 trace(Ray r, CameraData cam, bvhDeviceData bhv, unsigned int seed)
{
    color attenuation{1, 1, 1};
    color pixel{0, 0, 0};

    for (int i = 0; i < cam.maxDepth; i++)
    {
        HitRecord closestRec;
        closestRec.t = 1e30f;
        bool hitAny = intersectBVH(r, bhv, closestRec);

        if (!hitAny)
        {
            float t = 0.5f * (r.dir.y + 1.0f);
            pixel = pixel + attenuation * ((1.0f - t) * color{1.0f, 1.0f, 1.0f} + t * color{0.5f, 0.7f, 1.0f});
            break;
        }

        if (bhv.materials[closestRec.hitMatID].type == EMISSIVE)
        {
            pixel = pixel + attenuation * bhv.materials[closestRec.hitMatID].albedo;
            break;
        }

        r = scatter(r, closestRec, bhv.materials, attenuation, seed);
    }
    return pixel;
}

__global__ void render(vec3 *image, int w, int h, CameraData cam, bvhDeviceData bhv, unsigned int spp)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;
    if (x >= w || y >= h)
        return;

    unsigned int seed = y * w + x + spp * 15485863u; // 每帧换种子，避免固定噪声
    float u = float(x) + random_float(seed);
    float v = float(y) + random_float(seed);
    Ray r = getRay(cam, u, v);

    vec3 c = trace(r, cam, bhv, seed);
    image[y * w + x] = image[y * w + x] + c;
}

// 主机端随机数（固定种子，可复现）
std::mt19937 rng(20260818);
std::uniform_real_distribution<float> dist01(0.0f, 1.0f);

float random_float_host() { return dist01(rng); }
float random_float_host(float lo, float hi) { return lo + (hi - lo) * dist01(rng); }

// 用 assimp 加载模型 → 局部空间 mesh（变换交给节点），整个模型一个材质组
static bool loadMesh(const char *path, int matId, mesh &out)
{
    Assimp::Importer importer;
    const aiScene *s = importer.ReadFile(path,
                                         aiProcess_Triangulate | aiProcess_JoinIdenticalVertices | aiProcess_GenNormals);

    if (!s || !s->mRootNode || (s->mFlags & AI_SCENE_FLAGS_INCOMPLETE))
    {
        std::cerr << "Assimp error: " << importer.GetErrorString() << std::endl;
        return false;
    }

    size_t triCount = 0;
    for (unsigned int m = 0; m < s->mNumMeshes; m++)
    {
        const aiMesh *am = s->mMeshes[m];
        uint32_t base = static_cast<uint32_t>(out.positions.size());
        for (unsigned int v = 0; v < am->mNumVertices; v++)
        {
            const aiVector3D &p = am->mVertices[v];
            out.positions.push_back(point3(p.x, p.y, p.z));
        }
        for (unsigned int f = 0; f < am->mNumFaces; f++)
        {
            const aiFace &face = am->mFaces[f];
            if (face.mNumIndices != 3)
                continue;
            out.indices.push_back(base + face.mIndices[0]);
            out.indices.push_back(base + face.mIndices[1]);
            out.indices.push_back(base + face.mIndices[2]);
            triCount++;
        }
    }
    // 整个模型一个材质组
    out.primitives.push_back({0, static_cast<uint32_t>(out.indices.size()), matId});
    return triCount > 0;
}

int main()
{
    glfwInit();
    glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);

    // 相机参数（纯数据）→ freeCamera 里 buildCamera 生成 CameraData
    CameraParams camP;
    camP.center = {0.0f, 1.1f, 3.5f};
    camP.lookDir = forwardDir(0.0f, -0.057f);
    camP.width = width;
    camP.height = height;
    camP.samples = 500; // 预览用，最终渲染可调高到 500
    camP.maxDepth = 50;

    // ===== 搭场景（可编辑的局部坐标系）→ bake 出世界数据 =====
    Scene scene;

    // 材质表（ID 引用）
    auto addMat = [&scene](const Material &m)
    {
        scene.materials.push_back(m);
        return static_cast<int>(scene.materials.size() - 1);
    };
    const int matWhite  = addMat(Material{LAMBERTIAN, {0.73f, 0.73f, 0.73f}});
    const int matRed    = addMat(Material{LAMBERTIAN, {0.63f, 0.065f, 0.05f}});
    const int matGreen  = addMat(Material{LAMBERTIAN, {0.14f, 0.45f, 0.09f}});
    const int matLight  = addMat(Material{EMISSIVE, color{1.0f, 0.95f, 0.9f} * 12.0f});
    const int matMonkey = addMat(Material{METAL, {0.65f, 0.65f, 0.65f}, 0.05f});

    // 康奈尔盒 mesh（局部空间，每三角形一个 primitive 携带材质）
    mesh box;
    auto boxTri = [&box](const vec3 &a, const vec3 &b, const vec3 &c, int matId)
    {
        uint32_t base = (uint32_t)box.positions.size();
        box.positions.push_back(a);
        box.positions.push_back(b);
        box.positions.push_back(c);
        box.indices.push_back(base);
        box.indices.push_back(base + 1);
        box.indices.push_back(base + 2);
        box.primitives.push_back({(uint32_t)(box.indices.size() - 3), 3, matId});
    };
    // 地板 (y=0)
    boxTri({-1, 0, -1}, {1, 0, 1}, {1, 0, -1}, matWhite);
    boxTri({-1, 0, -1}, {-1, 0, 1}, {1, 0, 1}, matWhite);
    // 天花板 (y=2)
    boxTri({-1, 2, -1}, {1, 2, -1}, {1, 2, 1}, matWhite);
    boxTri({-1, 2, -1}, {1, 2, 1}, {-1, 2, 1}, matWhite);
    // 后墙 (z=-1)
    boxTri({-1, 0, -1}, {1, 0, -1}, {1, 2, -1}, matWhite);
    boxTri({-1, 0, -1}, {1, 2, -1}, {-1, 2, -1}, matWhite);
    // 左墙 (x=-1, 红)
    boxTri({-1, 0, -1}, {-1, 2, 1}, {-1, 0, 1}, matRed);
    boxTri({-1, 0, -1}, {-1, 2, -1}, {-1, 2, 1}, matRed);
    // 右墙 (x=+1, 绿)
    boxTri({1, 0, -1}, {1, 0, 1}, {1, 2, 1}, matGreen);
    boxTri({1, 0, -1}, {1, 2, 1}, {1, 2, -1}, matGreen);
    // 发光面板（灯光）
    boxTri({-0.4f, 1.99f, -0.5f}, {0.4f, 1.99f, 0.5f}, {0.4f, 1.99f, -0.5f}, matLight);
    boxTri({-0.4f, 1.99f, -0.5f}, {-0.4f, 1.99f, 0.5f}, {0.4f, 1.99f, 0.5f}, matLight);

    // 猴头 mesh（局部空间）
    mesh monkey;
    if (!loadMesh("MonkeyHead.obj", matMonkey, monkey))
    {
        std::cerr << "Failed to load MonkeyHead.obj" << std::endl;
        return 1;
    }
    std::cout << "monkey triangles: " << monkey.indices.size() / 3 << '\n';

    // 节点树：根(0) → 盒节点、猴头节点
    scene.nodes.push_back({}); // 根（世界）
    sceneNode boxNode;
    boxNode.parent = 0;
    boxNode.meshID = (int32_t)scene.meshes.size();
    scene.meshes.push_back(box);
    scene.nodes[0].children.push_back((int32_t)scene.nodes.size());
    scene.nodes.push_back(boxNode);

    sceneNode monkeyNode;
    monkeyNode.parent = 0;
    monkeyNode.meshID = (int32_t)scene.meshes.size();
    monkeyNode.local.scale = {0.46f, 0.46f, 0.46f};  // 缩小到 1/10 体积
    monkeyNode.local.position = {0.0f, 0.85f, 0.0f}; // 盒内中间偏上
    scene.meshes.push_back(monkey);
    scene.nodes[0].children.push_back((int32_t)scene.nodes.size());
    scene.nodes.push_back(monkeyNode);

    // bake：场景 → 世界空间平铺数据（唯一读 Scene 的入口）
    bakeScene baked = bake(scene);
    std::cout << "triangles: " << baked.indices.size() / 3
              << ", materials: " << baked.materials.size() << '\n';

    // BVH（新 API：顶点 + 索引）
    bvhTree bvh = bvhTree::build(baked.positions, baked.indices);

    // 上传顶点/索引/材质ID/材质表
    vec3 *d_positions = nullptr;
    uint32_t *d_indices = nullptr;
    int *d_triMaterial = nullptr;
    Material *d_materials = nullptr;
    cudaMalloc(&d_positions, baked.positions.size() * sizeof(vec3));
    cudaMemcpy(d_positions, baked.positions.data(), baked.positions.size() * sizeof(vec3), cudaMemcpyHostToDevice);
    cudaMalloc(&d_indices, baked.indices.size() * sizeof(uint32_t));
    cudaMemcpy(d_indices, baked.indices.data(), baked.indices.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMalloc(&d_triMaterial, baked.triMaterial.size() * sizeof(int));
    cudaMemcpy(d_triMaterial, baked.triMaterial.data(), baked.triMaterial.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&d_materials, baked.materials.size() * sizeof(Material));
    cudaMemcpy(d_materials, baked.materials.data(), baked.materials.size() * sizeof(Material), cudaMemcpyHostToDevice);

    bvhNode *d_nodes = nullptr;
    int *d_order = nullptr;
    if (!bvh.getTree().empty())
    {
        cudaMalloc(&d_nodes, bvh.getTree().size() * sizeof(bvhNode));
        cudaMemcpy(d_nodes, bvh.getTree().data(), bvh.getTree().size() * sizeof(bvhNode), cudaMemcpyHostToDevice);
        cudaMalloc(&d_order, bvh.getOrderPrims().size() * sizeof(int));
        cudaMemcpy(d_order, bvh.getOrderPrims().data(), bvh.getOrderPrims().size() * sizeof(int), cudaMemcpyHostToDevice);
    }
    bvhDeviceData bhvTree = {d_nodes, d_order, d_positions, d_indices, d_triMaterial, d_materials};

    // 渐进式累积缓冲（线性 float）+ 显示用 RGBA 缓冲
    cudaMalloc(&d_image, width * height * sizeof(vec3));
    cudaMemset(d_image, 0, width * height * sizeof(vec3));
    uchar4 *d_rgba;
    cudaMalloc(&d_rgba, width * height * sizeof(uchar4));

    // 供 Ctrl+S 导出当前帧使用（与屏幕同一个 uchar4 缓冲）
    h_rgba = new uchar4[width * height];

    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);

    Screen screen("shaders/vertex.vs", "shaders/frag.fs", width, height);

    unsigned int spp = 0;

    freeCamera view(camP, screen);

    bool wasMoving = false;
    while (!screen.close())
    {
        glfwPollEvents();

        bool moving = view.processKeyBoardInput();
        bool rotating = view.processMouseMovement(); // 左键拖动旋转视角

        // 相机在移动/转动，或“刚刚停下”的那一帧：清空累积缓冲，防止拖影
        if (moving || rotating || wasMoving)
        {
            cudaMemset(d_image, 0, width * height * sizeof(vec3));
            spp = 0;
        }
        wasMoving = moving || rotating;

        render<<<grid, block>>>(d_image, width, height, view.data, bhvTree, spp);
        spp++;

        toRGBA<<<grid, block>>>(d_image, width, height, spp, d_rgba);

        screen.draw(d_rgba, width, height);
    }

    cudaFree(d_image);
    cudaFree(d_rgba);
    cudaFree(d_positions);
    cudaFree(d_indices);
    cudaFree(d_triMaterial);
    cudaFree(d_materials);
    cudaFree(d_nodes);
    cudaFree(d_order);
    delete[] h_rgba;

    glfwTerminate();
    return 0;
}