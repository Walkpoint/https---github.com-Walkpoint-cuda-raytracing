#include <iostream>
#include <fstream>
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

const int width = 3840, height = 2160;

vec3 *d_image;
vec3 *h_image;

size_t pitch;

void write_file(std::ofstream &outfile, vec3 *image, int w, int h, Camera cam)
{
    outfile << "P3\n"
            << w << ' ' << h << "\n255\n";
    for (int i = 0; i < h; i++)
    {
        for (int j = 0; j < w; j++)
        {
            vec3 c = image[j + i * w];
            outfile << int(255.99f * sqrtf(c.x)) << ' '
                    << int(255.99f * sqrtf(c.y)) << ' '
                    << int(255.99f * sqrtf(c.z)) << '\n';
        }
    }

    std::cout << "Done.     \n";
}

__global__ void render(vec3 *image, size_t pitch, Camera cam, bvhDeviceData bhv)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;

    if (x >= cam.paintWidth || y >= cam.paintHeight)
        return;

    unsigned int seed = y * cam.paintWidth + x;

    color pixel = {0, 0, 0};
    for (int s = 0; s < cam.samples; s++)
    {
        float u = float(x) + random_float(seed);
        float v = float(y) + random_float(seed);

        Ray r = cam.getRay(float(u), float(v));

        color attenuation = {1, 1, 1};
        for (int i = 0; i < cam.maxDepth; i++)
        {
            HitRecord closestRec;
            closestRec.t = 1e30f;
            bool hitAny = intersectBVH(r, bhv, closestRec);
            if (hitAny)
            {
                if (closestRec.hitMat->type == EMISSIVE)
                {
                    // 命中发光体：累加自发光，终止该路径
                    pixel = pixel + attenuation * closestRec.hitMat->albedo;
                    break;
                }
                r = scatter(r, closestRec, attenuation, seed);
            }
            else
            {
                float t = 0.5f * (r.dir.y + 1.0f);
                pixel = pixel + attenuation * ((1.0f - t) * color{1.0f, 1.0f, 1.0f} + t * color{0.5f, 0.7f, 1.0f});
                break;
            }
        }
    }
    vec3 *row = (vec3 *)((char *)image + y * pitch);
    row[x] = pixel / cam.samples;
}

// 主机端随机数（固定种子，可复现）
std::mt19937 rng(20260818);
std::uniform_real_distribution<float> dist01(0.0f, 1.0f);

float random_float_host() { return dist01(rng); }
float random_float_host(float lo, float hi) { return lo + (hi - lo) * dist01(rng); }

// 绕 y 轴旋转
point3 rotate_y(const point3 &p, float cosA, float sinA)
{
    return {p.x * cosA + p.z * sinA, p.y, -p.x * sinA + p.z * cosA};
}

void add_cube(std::vector<Triangle> &tris, const point3 &center, float half, float yaw, const Material &mat)
{
    float cs = cosf(yaw), sn = sinf(yaw);
    auto corner = [&](float x, float y, float z)
    {
        return center + rotate_y(point3{x, y, z}, cs, sn);
    };
    point3 p0 = corner(-half, -half, -half);
    point3 p1 = corner(half, -half, -half);
    point3 p2 = corner(half, half, -half);
    point3 p3 = corner(-half, half, -half);
    point3 p4 = corner(-half, -half, half);
    point3 p5 = corner(half, -half, half);
    point3 p6 = corner(half, half, half);
    point3 p7 = corner(-half, half, half);

    tris.push_back(Triangle(p1, p2, p6, mat));
    tris.push_back(Triangle(p1, p6, p5, mat)); // +x 面
    tris.push_back(Triangle(p0, p4, p7, mat));
    tris.push_back(Triangle(p0, p7, p3, mat)); // -x 面
    tris.push_back(Triangle(p3, p7, p6, mat));
    tris.push_back(Triangle(p3, p6, p2, mat)); // +y 面
    tris.push_back(Triangle(p0, p1, p5, mat));
    tris.push_back(Triangle(p0, p5, p4, mat)); // -y 面
    tris.push_back(Triangle(p4, p5, p6, mat));
    tris.push_back(Triangle(p4, p6, p7, mat)); // +z 面
    tris.push_back(Triangle(p1, p0, p3, mat));
    tris.push_back(Triangle(p1, p3, p2, mat)); // -z 面
}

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

int main()
{
    std::ofstream ppm("image.ppm");

    // 相机：康奈尔盒，从正面看向盒内
    Camera cam(
        point3{0.0f, 1.1f, 3.5f},
        point3{0.0f, 0.9f, 0.0f} - point3{0.0f, 1.1f, 3.5f},
        vec3{0.0f, 1.0f, 0.0f},
        50.0f, 1.0f,
        width, height);
    cam.samples = 500; // 预览用 50，最终渲染可调高到 500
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

    cudaMallocPitch(&d_image, &pitch, width * sizeof(vec3), height);

    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);
    render<<<grid, block>>>(d_image, pitch, cam, bhvTree);
    cudaDeviceSynchronize();

    h_image = new vec3[width * height];
    cudaMemcpy2D(h_image, width * sizeof(vec3),
                 d_image, pitch,
                 width * sizeof(vec3), height,
                 cudaMemcpyDeviceToHost);

    write_file(ppm, h_image, width, height, cam);

    cudaFree(d_image);
    cudaFree(d_spheres);
    cudaFree(d_tris);
    delete[] h_image;
}