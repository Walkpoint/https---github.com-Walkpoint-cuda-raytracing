#include <iostream>
#include <fstream>
#include <cmath>

#include "vec3.cuh"
#include "math_utils.h"
#include "random.cuh"
#include "camera.cuh"
#include "sphere.cuh"
#include "collection.cuh"
#include "material.cuh"
#include "ray.cuh"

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
                Sphere &s = scene.spheres[k];
                if (s.hit(r, 0.001f, closestRec.t, tmpRec))
                {
                    closestRec = tmpRec;
                    hitIdx = k;
                }
            }
            if (hitIdx >= 0)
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
        point3{0.0f, 0.0f, 0.0f},
        point3{1.0f, 0.0f, 0.0f},
        vec3{0.0f, 1.0f, 0.0f},
        60.0f, 1.0f,
        width, height);
    cam.samples = 200;

    Material MatGround{EMISSIVE, {0.9f, 0.8f, 0.6f}};    // 暖色发光地面
    Material MatMetal {METAL,      {0.8f, 0.2f, 0.2f}, 0.0};
    Material MatGlass {DIELECTRIC, {1.0f, 1.0f, 1.0f}, 0.0f, 1.5f};
    Material MatBlue  {LAMBERTIAN, {0.2f, 0.2f, 0.8f}};

    Sphere h_spheres[] = {
        {point3{0.0f, -100.5f, -1.0f}, 100.0f, MatGround}, // 发光地面
        {point3{2.5f, 0.0f, -1.1f},     0.5f, MatMetal},  // 左 金属
        {point3{2.5f, 0.0f,  0.0f},     0.5f, MatGlass},  // 中 玻璃
        {point3{2.5f, 0.0f,  1.1f},     0.5f, MatBlue},   // 右 漫反射
    };
    int sphereCount = 4;

    Sphere *d_spheres;
    cudaMalloc(&d_spheres, sphereCount * sizeof(Sphere));
    cudaMemcpy(d_spheres, h_spheres, sphereCount * sizeof(Sphere), cudaMemcpyHostToDevice);

    Collection scene;
    scene.spheres = d_spheres;
    scene.sphereCount = sphereCount;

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
    delete[] h_image;
}