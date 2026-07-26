#include <iostream>
#include <fstream>
#include <cmath>
#include <vector>

#include "vec3.cuh"
#include "math_utils.h"
#include "random.cuh"
#include "camera.cuh"
#include "sphere.cuh"
#include "collection.cuh"
#include "material.cuh"
#include "ray.cuh"
#include "triangle.cuh"
#include "bvh.cuh"

const int width = 800, height = 600;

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
            outfile << int(255.99f * sqrtf(c.x())) << ' '
                    << int(255.99f * sqrtf(c.y())) << ' '
                    << int(255.99f * sqrtf(c.z())) << '\n';
        }
    }

    std::cout << "Done.     \n";
}

__global__ void render(vec3 *image, size_t pitch, Camera cam, Collection scene)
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
            int hitIdx = -1;
            for (int k = 0; k < scene.sphereCount; k++)
            {
                HitRecord tmpRec;
                if (scene.spheres[k].hit(r, 0.001f, closestRec.t, tmpRec))
                {
                    closestRec = tmpRec;
                    hitIdx = k;
                }
            }
            // 遍历三角形 BVH
            if (scene.triCount > 0)
            {
                HitRecord tmpRec;
                if (hit_bvh(scene.bvh, scene.tris, r, 0.001f, closestRec.t, tmpRec))
                {
                    closestRec = tmpRec;
                    hitIdx = -2;  // 标记命中三角形
                }
            }
            if (hitIdx != -1)
            {
                Ray scattered;
                if (scatter(r, closestRec, attenuation, scattered, seed))
                {
                    r = scattered;
                }
                else
                {
                    pixel = pixel + attenuation;
                    break;
                }
            }
            else
            {
                pixel = pixel + attenuation * color{0.0f, 0.0f, 0.0f};
                break;
            }
        }
    }
    vec3 *row = (vec3 *)((char *)image + y * pitch);
    row[x] = pixel / cam.samples;
}

int main()
{
    std::ofstream ppm("image.ppm");

    Camera cam(
        point3{0.0f, 0.5f, 0.0f},       // 相机稍高于地面
        point3{1.0f, -0.15f, 0.0f},     // 略微俯视
        vec3{0.0f, 1.0f, 0.0f},
        60.0f, 1.0f,
        width, height);
    cam.samples = 200;

    Material MatFloor   {EMISSIVE,    {1.0f, 0.95f, 0.8f}};
    Material MatTri     {LAMBERTIAN,  {0.8f, 0.2f, 0.2f}};
    Material MatMetal   {METAL,       {0.8f, 0.6f, 0.2f}, 0.0};
    Material MatGlass   {DIELECTRIC,  {1.0f, 1.0f, 1.0f}, 0.0f, 1.5f};
    Material MatBlue    {LAMBERTIAN,  {0.2f, 0.2f, 0.8f}};

    // 球体
    Sphere h_spheres[] = {
        {point3{2.5f, 0.0f, -1.1f}, 0.5f, MatMetal},
        {point3{2.5f, 0.0f,  0.0f}, 0.5f, MatGlass},
        {point3{2.5f, 0.0f,  1.1f}, 0.5f, MatBlue},
    };
    int sphereCount = 3;

    // 三角形：发光地板 (大矩形 = 2 个三角形) + 一个彩色浮空三角
    std::vector<Triangle> h_tris;
    float floorY = -1.0f, floorSize = 20.0f;
    // 地板三角 1
    h_tris.push_back({{ -floorSize, floorY, -floorSize},
                      {  floorSize, floorY, -floorSize},
                      {  floorSize, floorY,  floorSize}, MatFloor});
    // 地板三角 2
    h_tris.push_back({{ -floorSize, floorY, -floorSize},
                      {  floorSize, floorY,  floorSize},
                      { -floorSize, floorY,  floorSize}, MatFloor});
    // 浮空红色三角
    h_tris.push_back({{3.5f, 0.3f, -0.3f},
                      {4.0f, 0.3f,  0.5f},
                      {3.0f, 1.5f,  0.1f}, MatTri});

    // 建 BVH
    std::vector<BVHNode> h_bvh;
    build_bvh(h_bvh, h_tris, 0, (int)h_tris.size());

    Sphere *d_spheres;
    cudaMalloc(&d_spheres, sphereCount * sizeof(Sphere));
    cudaMemcpy(d_spheres, h_spheres, sphereCount * sizeof(Sphere), cudaMemcpyHostToDevice);

    Triangle *d_tris = nullptr;
    BVHNode  *d_bvh  = nullptr;
    if (!h_tris.empty())
    {
        cudaMalloc(&d_tris, h_tris.size() * sizeof(Triangle));
        cudaMemcpy(d_tris, h_tris.data(), h_tris.size() * sizeof(Triangle), cudaMemcpyHostToDevice);
        cudaMalloc(&d_bvh, h_bvh.size() * sizeof(BVHNode));
        cudaMemcpy(d_bvh, h_bvh.data(), h_bvh.size() * sizeof(BVHNode), cudaMemcpyHostToDevice);
    }

    Collection scene;
    scene.spheres     = d_spheres;
    scene.sphereCount = sphereCount;
    scene.tris        = d_tris;
    scene.triCount    = (int)h_tris.size();
    scene.bvh         = d_bvh;

    cudaMallocPitch(&d_image, &pitch, width * sizeof(vec3), height);

    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);
    render<<<grid, block>>>(d_image, pitch, cam, scene);
    cudaDeviceSynchronize();

    h_image = new vec3[width * height];
    cudaMemcpy2D(h_image, width * sizeof(vec3),
                 d_image, pitch,
                 width * sizeof(vec3), height,
                 cudaMemcpyDeviceToHost);

    write_file(ppm, h_image, width, height, cam);

    cudaFree(d_image);
    cudaFree(d_spheres);
    if (d_tris) cudaFree(d_tris);
    if (d_bvh)  cudaFree(d_bvh);
    delete[] h_image;
}