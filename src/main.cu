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
#include "sphere.cuh"
#include "triangle.cuh"
#include "collection.cuh"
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

__device__ vec3 trace(Ray r, Camera cam, bvhDeviceData bhv, unsigned int seed)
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

        if (closestRec.hitMat->type == EMISSIVE)
        {
            pixel = pixel + attenuation * closestRec.hitMat->albedo;
            break;
        }

        r = scatter(r, closestRec, attenuation, seed);
    }
    return pixel;
}

__global__ void render(vec3 *image, int w, int h, Camera cam, bvhDeviceData bhv, unsigned int spp)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;
    if (x >= w || y >= h)
        return;

    unsigned int seed = y * w + x + spp * 15485863u; // 每帧换种子，避免固定噪声
    float u = float(x) + random_float(seed);
    float v = float(y) + random_float(seed);
    Ray r = cam.getRay(u, v);

    vec3 c = trace(r, cam, bhv, seed);
    image[y * w + x] = image[y * w + x] + c;
}

// 主机端随机数（固定种子，可复现）
std::mt19937 rng(20260818);
std::uniform_real_distribution<float> dist01(0.0f, 1.0f);

float random_float_host() { return dist01(rng); }
float random_float_host(float lo, float hi) { return lo + (hi - lo) * dist01(rng); }

// 用 assimp 加载模型 → 三角形列表（整个模型统一材质，可缩放/平移）
std::vector<Triangle> loadMesh(const char *path, const Material &mat,
                               float scale, const point3 &offset)
{
    std::vector<Triangle> tris;

    Assimp::Importer importer;
    const aiScene *scene = importer.ReadFile(path,
                                             aiProcess_Triangulate | aiProcess_JoinIdenticalVertices | aiProcess_GenNormals);

    if (!scene || !scene->mRootNode || (scene->mFlags & AI_SCENE_FLAGS_INCOMPLETE))
    {
        std::cerr << "Assimp error: " << importer.GetErrorString() << std::endl;
        return tris;
    }

    for (unsigned int m = 0; m < scene->mNumMeshes; m++)
    {
        const aiMesh *mesh = scene->mMeshes[m];
        for (unsigned int f = 0; f < mesh->mNumFaces; f++)
        {
            const aiFace &face = mesh->mFaces[f];
            if (face.mNumIndices != 3)
                continue;

            auto toVec3 = [](const aiVector3D &v)
            { return point3(v.x, v.y, v.z); };

            point3 v0 = offset + toVec3(mesh->mVertices[face.mIndices[0]]) * scale;
            point3 v1 = offset + toVec3(mesh->mVertices[face.mIndices[1]]) * scale;
            point3 v2 = offset + toVec3(mesh->mVertices[face.mIndices[2]]) * scale;
            tris.push_back(Triangle(v0, v1, v2, mat));
        }
    }
    return tris;
}

// 相机朝向（yaw: 左右旋转, pitch: 上下俯仰）
static vec3 forwardDir(float yaw, float pitch)
{
    return {cosf(pitch) * sinf(yaw), sinf(pitch), -cosf(pitch) * cosf(yaw)};
}

int main()
{
    glfwInit();
    glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);

    float yaw = 0.0f;
    float pitch = -0.057f;
    Camera cam({0.0f, 1.1f, 3.5f}, forwardDir(yaw, pitch),
               vec3{0.0f, 1.0f, 0.0f},
               50.0f, 1.0f,
               width, height);
    cam.samples = 500; // 预览用，最终渲染可调高到 500
    cam.maxDepth = 50;

    std::vector<Sphere> h_spheres;
    std::vector<Triangle> h_tris;

    // 康奈尔盒：x∈[-1,1], y∈[0,2], z∈[-1,1]（正面开口），所有墙法线朝盒内
    Material whiteMat{LAMBERTIAN, {0.73f, 0.73f, 0.73f}};
    Material redMat{LAMBERTIAN, {0.63f, 0.065f, 0.05f}};
    Material greenMat{LAMBERTIAN, {0.14f, 0.45f, 0.09f}};

    // 地板 (y=0, 法线 +y)
    h_tris.push_back(Triangle(point3{-1, 0, -1}, point3{1, 0, 1}, point3{1, 0, -1}, whiteMat));
    h_tris.push_back(Triangle(point3{-1, 0, -1}, point3{-1, 0, 1}, point3{1, 0, 1}, whiteMat));
    // 天花板 (y=2, 法线 -y)
    h_tris.push_back(Triangle(point3{-1, 2, -1}, point3{1, 2, -1}, point3{1, 2, 1}, whiteMat));
    h_tris.push_back(Triangle(point3{-1, 2, -1}, point3{1, 2, 1}, point3{-1, 2, 1}, whiteMat));
    // 后墙 (z=-1, 法线 +z)
    h_tris.push_back(Triangle(point3{-1, 0, -1}, point3{1, 0, -1}, point3{1, 2, -1}, whiteMat));
    h_tris.push_back(Triangle(point3{-1, 0, -1}, point3{1, 2, -1}, point3{-1, 2, -1}, whiteMat));
    // 左墙 (x=-1, 法线 +x, 红色)
    h_tris.push_back(Triangle(point3{-1, 0, -1}, point3{-1, 2, 1}, point3{-1, 0, 1}, redMat));
    h_tris.push_back(Triangle(point3{-1, 0, -1}, point3{-1, 2, -1}, point3{-1, 2, 1}, redMat));
    // 右墙 (x=+1, 法线 -x, 绿色)
    h_tris.push_back(Triangle(point3{1, 0, -1}, point3{1, 0, 1}, point3{1, 2, 1}, greenMat));
    h_tris.push_back(Triangle(point3{1, 0, -1}, point3{1, 2, 1}, point3{1, 2, -1}, greenMat));

    // 天花板内嵌发光面板（灯光）
    Material lightMat{EMISSIVE, color{1.0f, 0.95f, 0.9f} * 12.0f};
    h_tris.push_back(Triangle(point3{-0.4f, 1.99f, -0.5f}, point3{0.4f, 1.99f, 0.5f}, point3{0.4f, 1.99f, -0.5f}, lightMat));
    h_tris.push_back(Triangle(point3{-0.4f, 1.99f, -0.5f}, point3{-0.4f, 1.99f, 0.5f}, point3{0.4f, 1.99f, 0.5f}, lightMat));

    // 猴头：缩小到原体积的 1/10（scale = cbrt(0.1) ≈ 0.46），放盒内中间偏上
    Material monkeyMat{METAL, {0.65f, 0.65f, 0.65f}, 0.05f};
    std::vector<Triangle> monkey = loadMesh("MonkeyHead.obj", monkeyMat, 0.46f, point3{0.0f, 0.85f, 0.0f});
    if (monkey.empty())
    {
        std::cerr << "Failed to load MonkeyHead.obj" << std::endl;
        return 1;
    }
    h_tris.insert(h_tris.end(), monkey.begin(), monkey.end());
    std::cout << "monkey triangles: " << monkey.size() << '\n';

    int sphereCount = h_spheres.size();
    int triangleCount = h_tris.size();

    Sphere *d_spheres = nullptr;
    if (sphereCount > 0)
    {
        cudaMalloc(&d_spheres, sphereCount * sizeof(Sphere));
        cudaMemcpy(d_spheres, h_spheres.data(), sphereCount * sizeof(Sphere), cudaMemcpyHostToDevice);
    }

    Triangle *d_tris;
    cudaMalloc(&d_tris, triangleCount * sizeof(Triangle));
    cudaMemcpy(d_tris, h_tris.data(), triangleCount * sizeof(Triangle), cudaMemcpyHostToDevice);

    bvhTree bvh = bvhTree::build(h_tris, h_spheres);
    bvhNode *d_nodes;
    int *d_order;
    if (!bvh.getTree().empty())
    {
        cudaMalloc(&d_nodes, bvh.getTree().size() * sizeof(bvhNode));
        cudaMemcpy(d_nodes, bvh.getTree().data(), bvh.getTree().size() * sizeof(bvhNode), cudaMemcpyHostToDevice);
        cudaMalloc(&d_order, bvh.getOrderPrims().size() * sizeof(int));
        cudaMemcpy(d_order, bvh.getOrderPrims().data(), bvh.getOrderPrims().size() * sizeof(int), cudaMemcpyHostToDevice);
    }
    bvhDeviceData bhvTree = {d_nodes, d_order, d_tris, d_spheres};

    std::cout << "spheres: " << sphereCount << ", triangles: " << triangleCount << '\n';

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

    freeCamera view(cam, screen);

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

        render<<<grid, block>>>(d_image, width, height, view.camera, bhvTree, spp);
        spp++;

        toRGBA<<<grid, block>>>(d_image, width, height, spp, d_rgba);

        screen.draw(d_rgba, width, height);
    }

    cudaFree(d_image);
    cudaFree(d_rgba);
    cudaFree(d_spheres);
    cudaFree(d_tris);
    delete[] h_rgba;

    glfwTerminate();
    return 0;
}