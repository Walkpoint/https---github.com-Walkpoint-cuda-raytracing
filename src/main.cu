#include <iostream>
#include <cmath>
#include <vector>

#include "vec3.cuh"
#include "math_utils.h"
#include "random.cuh"
#include "camera.cuh"
#include "material.cuh"
#include "scene.h"
#include "bake.h"
#include "gltf_loader.h"
#include "bvh.h"
#include "bvh_gpu.cuh"
#include "deviceBuffer.h"

#define GLFW_INCLUDE_NONE // 阻止 GLFW 引入 gl.h
#include <GLFW/glfw3.h>
#include "glad/glad.h"
#include <cuda_gl_interop.h>

#include "shader/shader.h"
#include "screen.h"
#include "freecamera.h"

const int width = 1920, height = 1080;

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

    // 节点树：根(0) → 盒节点
    scene.nodes.push_back({}); // 根（世界）
    sceneNode boxNode;
    boxNode.parent = 0;
    boxNode.meshID = (int32_t)scene.meshes.size();
    scene.nodes[0].children.push_back((int32_t)scene.nodes.size());
    scene.nodes.push_back(boxNode);

    // 猴头：用统一加载器（Assimp 读 .obj/.gltf，材质从文件来）
    // glTF 单位是米（Blender 默认 1 单位 = 1 米）；模型太大/小就调 loadModel 的 scale 参数
    int32_t myscene = loadModel("mymodel.glb", scene, 0.46f);
    if (myscene < 0)
    {
        std::cerr << "Failed to load file" << std::endl;
        return 1;
    }
    scene.nodes[myscene].local.position = {0.0f, 0.85f, 0.0f}; // 盒内中间偏上

    // bake：场景 → 世界空间平铺数据（唯一读 Scene 的入口）
    bakeScene baked = bake(scene);
    std::cout << "triangles: " << baked.indices.size() / 3
              << ", materials: " << baked.materials.size() << '\n';

    // BVH（新 API：顶点 + 索引）
    bvhTree bvh = bvhTree::build(baked.positions, baked.indices);

    // 上传顶点/索引/材质ID/材质表（RAII：作用域结束自动释放，无需手动 cudaFree）
    deviceBuffer<vec3> d_positions;
    d_positions.upload(baked.positions);
    deviceBuffer<uint32_t> d_indices;
    d_indices.upload(baked.indices);
    deviceBuffer<int> d_triMaterial;
    d_triMaterial.upload(baked.triMaterial);
    deviceBuffer<Material> d_materials;
    d_materials.upload(baked.materials);

    deviceBuffer<bvhNode> d_nodes;
    deviceBuffer<int> d_order;
    if (!bvh.getTree().empty())
    {
        d_nodes.upload(bvh.getTree());
        d_order.upload(bvh.getOrderPrims());
    }
    bvhDeviceData bhvTree = {d_nodes.get(), d_order.get(),
                             d_positions.get(), d_indices.get(),
                             d_triMaterial.get(), d_materials.get()};

    // 渐进式累积缓冲（线性 float）+ 显示用 RGBA 缓冲
    deviceBuffer<vec3> d_image(width * height);
    d_image.zero();
    deviceBuffer<uchar4> d_rgba(width * height);

    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);

    Screen screen("shaders/vertex.vs", "shaders/frag.fs", width, height);

    unsigned int spp = 0;

    freeCamera view(camP, screen);

    bool wasMoving = false;
    double lastTime = glfwGetTime();
    while (!screen.close())
    {
        glfwPollEvents();

        // 帧间隔 dt（秒）：移动速度不随帧率变化
        double now = glfwGetTime();
        float dt = float(now - lastTime);
        lastTime = now;

        bool moving = view.processKeyBoardInput(dt);
        bool rotating = view.processMouseMovement(); // 左键拖动旋转视角

        // 相机在移动/转动，或“刚刚停下”的那一帧：清空累积缓冲，防止拖影
        if (moving || rotating || wasMoving)
        {
            d_image.zero();
            spp = 0;
        }
        wasMoving = moving || rotating;

        render<<<grid, block>>>(d_image.get(), width, height, view.data, bhvTree, spp);
        spp++;

        toRGBA<<<grid, block>>>(d_image.get(), width, height, spp, d_rgba.get());

        screen.draw(d_rgba.get(), width, height);
    }

    // 所有设备缓冲由 deviceBuffer 析构自动释放
    glfwTerminate();
    return 0;
}