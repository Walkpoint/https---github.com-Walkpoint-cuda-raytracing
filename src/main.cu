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

// 追加一个三角形（3 个世界顶点 + 材质 ID）到世界缓冲
static void addTri(std::vector<vec3> &pos, std::vector<uint32_t> &idx, std::vector<int> &triMat,
                   const point3 &a, const point3 &b, const point3 &c, int matId)
{
    uint32_t base = static_cast<uint32_t>(pos.size());
    pos.push_back(a);
    pos.push_back(b);
    pos.push_back(c);
    idx.push_back(base);
    idx.push_back(base + 1);
    idx.push_back(base + 2);
    triMat.push_back(matId);
}

// 用 assimp 加载模型 → 追加到世界顶点/索引/材质缓冲（整个模型统一材质，可缩放/平移）
static bool loadMesh(const char *path, float scale, const point3 &offset, int matId,
                     std::vector<vec3> &pos, std::vector<uint32_t> &idx, std::vector<int> &triMat)
{
    Assimp::Importer importer;
    const aiScene *scene = importer.ReadFile(path,
                                             aiProcess_Triangulate | aiProcess_JoinIdenticalVertices | aiProcess_GenNormals);

    if (!scene || !scene->mRootNode || (scene->mFlags & AI_SCENE_FLAGS_INCOMPLETE))
    {
        std::cerr << "Assimp error: " << importer.GetErrorString() << std::endl;
        return false;
    }

    size_t triCount = 0;
    for (unsigned int m = 0; m < scene->mNumMeshes; m++)
    {
        const aiMesh *mesh = scene->mMeshes[m];
        uint32_t base = static_cast<uint32_t>(pos.size());
        for (unsigned int v = 0; v < mesh->mNumVertices; v++)
        {
            const aiVector3D &p = mesh->mVertices[v];
            pos.push_back(offset + point3(p.x, p.y, p.z) * scale);
        }
        for (unsigned int f = 0; f < mesh->mNumFaces; f++)
        {
            const aiFace &face = mesh->mFaces[f];
            if (face.mNumIndices != 3)
                continue;
            idx.push_back(base + face.mIndices[0]);
            idx.push_back(base + face.mIndices[1]);
            idx.push_back(base + face.mIndices[2]);
            triMat.push_back(matId);
            triCount++;
        }
    }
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

    // 世界空间平铺缓冲：顶点 / 索引 / 每三角形材质ID
    std::vector<vec3> worldPos;
    std::vector<uint32_t> worldIdx;
    std::vector<int> triMaterial;

    // 材质表（用 ID 引用）
    std::vector<Material> h_materials;
    auto addMaterial = [&h_materials](const Material &m)
    {
        h_materials.push_back(m);
        return static_cast<int>(h_materials.size() - 1);
    };
    const int matWhite  = addMaterial(Material{LAMBERTIAN, {0.73f, 0.73f, 0.73f}});
    const int matRed    = addMaterial(Material{LAMBERTIAN, {0.63f, 0.065f, 0.05f}});
    const int matGreen  = addMaterial(Material{LAMBERTIAN, {0.14f, 0.45f, 0.09f}});
    const int matLight  = addMaterial(Material{EMISSIVE, color{1.0f, 0.95f, 0.9f} * 12.0f});
    const int matMonkey = addMaterial(Material{METAL, {0.65f, 0.65f, 0.65f}, 0.05f});

    // 康奈尔盒：x∈[-1,1], y∈[0,2], z∈[-1,1]（正面开口），所有墙法线朝盒内
    // 地板 (y=0, 法线 +y)
    addTri(worldPos, worldIdx, triMaterial, {-1, 0, -1}, {1, 0, 1}, {1, 0, -1}, matWhite);
    addTri(worldPos, worldIdx, triMaterial, {-1, 0, -1}, {-1, 0, 1}, {1, 0, 1}, matWhite);
    // 天花板 (y=2, 法线 -y)
    addTri(worldPos, worldIdx, triMaterial, {-1, 2, -1}, {1, 2, -1}, {1, 2, 1}, matWhite);
    addTri(worldPos, worldIdx, triMaterial, {-1, 2, -1}, {1, 2, 1}, {-1, 2, 1}, matWhite);
    // 后墙 (z=-1, 法线 +z)
    addTri(worldPos, worldIdx, triMaterial, {-1, 0, -1}, {1, 0, -1}, {1, 2, -1}, matWhite);
    addTri(worldPos, worldIdx, triMaterial, {-1, 0, -1}, {1, 2, -1}, {-1, 2, -1}, matWhite);
    // 左墙 (x=-1, 法线 +x, 红色)
    addTri(worldPos, worldIdx, triMaterial, {-1, 0, -1}, {-1, 2, 1}, {-1, 0, 1}, matRed);
    addTri(worldPos, worldIdx, triMaterial, {-1, 0, -1}, {-1, 2, -1}, {-1, 2, 1}, matRed);
    // 右墙 (x=+1, 法线 -x, 绿色)
    addTri(worldPos, worldIdx, triMaterial, {1, 0, -1}, {1, 0, 1}, {1, 2, 1}, matGreen);
    addTri(worldPos, worldIdx, triMaterial, {1, 0, -1}, {1, 2, 1}, {1, 2, -1}, matGreen);

    // 天花板内嵌发光面板（灯光）
    addTri(worldPos, worldIdx, triMaterial, {-0.4f, 1.99f, -0.5f}, {0.4f, 1.99f, 0.5f}, {0.4f, 1.99f, -0.5f}, matLight);
    addTri(worldPos, worldIdx, triMaterial, {-0.4f, 1.99f, -0.5f}, {-0.4f, 1.99f, 0.5f}, {0.4f, 1.99f, 0.5f}, matLight);

    // 猴头：缩小到原体积的 1/10（scale = cbrt(0.1) ≈ 0.46），放盒内中间偏上
    size_t triBefore = worldIdx.size() / 3;
    if (!loadMesh("MonkeyHead.obj", 0.46f, point3{0.0f, 0.85f, 0.0f}, matMonkey,
                  worldPos, worldIdx, triMaterial))
    {
        std::cerr << "Failed to load MonkeyHead.obj" << std::endl;
        return 1;
    }
    std::cout << "monkey triangles: " << (worldIdx.size() / 3 - triBefore) << '\n';

    const int triangleCount = static_cast<int>(worldIdx.size() / 3);
    std::cout << "triangles: " << triangleCount << ", materials: " << h_materials.size() << '\n';

    // BVH（新 API：顶点 + 索引）
    bvhTree bvh = bvhTree::build(worldPos, worldIdx);

    // 上传顶点/索引/材质ID/材质表
    vec3 *d_positions = nullptr;
    uint32_t *d_indices = nullptr;
    int *d_triMaterial = nullptr;
    Material *d_materials = nullptr;
    cudaMalloc(&d_positions, worldPos.size() * sizeof(vec3));
    cudaMemcpy(d_positions, worldPos.data(), worldPos.size() * sizeof(vec3), cudaMemcpyHostToDevice);
    cudaMalloc(&d_indices, worldIdx.size() * sizeof(uint32_t));
    cudaMemcpy(d_indices, worldIdx.data(), worldIdx.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMalloc(&d_triMaterial, triMaterial.size() * sizeof(int));
    cudaMemcpy(d_triMaterial, triMaterial.data(), triMaterial.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&d_materials, h_materials.size() * sizeof(Material));
    cudaMemcpy(d_materials, h_materials.data(), h_materials.size() * sizeof(Material), cudaMemcpyHostToDevice);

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