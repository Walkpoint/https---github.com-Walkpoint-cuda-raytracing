#include <iostream>
#include <fstream>
#include <cmath>

#include "vec3.cuh"
#include "math_utils.h"
#include "random.cuh"
#include "camera.cuh"
#include "sphere.cuh"
#include "triangle.cuh"
#include "collection.cuh"
#include "material.cuh"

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
            bool hitAny = false;
            for (int k = 0; k < scene.sphereCount; k++)
            {
                HitRecord tmpRec;
                Sphere &s = scene.spheres[k];
                if (s.hit(r, 0.001f, closestRec.t, tmpRec))
                {
                    closestRec = tmpRec;
                    hitAny = true;
                }
            }
            for (int k = 0; k < scene.triangleCount; k++)
            {
                HitRecord tmpRec;
                Triangle &tri = scene.triangles[k];
                if (tri.hit(r, 0.001f, closestRec.t, tmpRec))
                {
                    closestRec = tmpRec;
                    hitAny = true;
                }
            }
            if (hitAny)
            {
                r = scatter(r, closestRec, attenuation, seed);
            }
            else
            {
                float t = 0.5f * (r.direction().y() + 1.0f);
                pixel = pixel + attenuation * ((1.0f - t) * color{1.0f, 1.0f, 1.0f} + t * color{0.5f, 0.7f, 1.0f});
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

    Material Mat1{LAMBERTIAN, {0.8f, 0.8f, 0.0f}};
    Material Mat2{METAL, {0.8f, 0.2f, 0.2f}, 0.0};
    Material Mat3{LAMBERTIAN, {0.2f, 0.8f, 0.2f}};
    Material MatGlass{DIELECTRICS, {1.0f, 1.0f, 1.0f}, 0.0f, 0.0f, 2.0f}; // 玻璃 ior = 1.5

    Sphere h_spheres[] = {
        {point3{0.0f, -100.5f, -1.0f}, 100.0f, Mat1}, // ground
        {point3{2.5f, 0.0f, 0.0f}, 0.5f, Mat3},       // 中 绿色
        {point3{2.5f, 0.05f, 1.1f}, 0.5f, MatGlass},  // 右 玻璃（抬高 0.05 避免与地面相切）
    };
    int sphereCount = 3;

    Sphere *d_spheres;
    cudaMalloc(&d_spheres, sphereCount * sizeof(Sphere));
    cudaMemcpy(d_spheres, h_spheres, sphereCount * sizeof(Sphere), cudaMemcpyHostToDevice);

    // 12 个三角形搭一个立方体，替代原来的红色金属球（边长 0.8，体积与半径 0.5 的球相近）
    const float h = 0.4f;
    const point3 c{2.5f, 0.0f, -1.1f};
    point3 p0 = c + point3{-h, -h, -h};
    point3 p1 = c + point3{ h, -h, -h};
    point3 p2 = c + point3{ h,  h, -h};
    point3 p3 = c + point3{-h,  h, -h};
    point3 p4 = c + point3{-h, -h,  h};
    point3 p5 = c + point3{ h, -h,  h};
    point3 p6 = c + point3{ h,  h,  h};
    point3 p7 = c + point3{-h,  h,  h};

    Triangle h_tris[] = {
        // +x 面
        Triangle(p1, p2, p6, Mat2), Triangle(p1, p6, p5, Mat2),
        // -x 面
        Triangle(p0, p4, p7, Mat2), Triangle(p0, p7, p3, Mat2),
        // +y 面
        Triangle(p3, p7, p6, Mat2), Triangle(p3, p6, p2, Mat2),
        // -y 面
        Triangle(p0, p1, p5, Mat2), Triangle(p0, p5, p4, Mat2),
        // +z 面
        Triangle(p4, p5, p6, Mat2), Triangle(p4, p6, p7, Mat2),
        // -z 面
        Triangle(p1, p0, p3, Mat2), Triangle(p1, p3, p2, Mat2),
    };
    int triangleCount = 12;

    Triangle *d_tris;
    cudaMalloc(&d_tris, triangleCount * sizeof(Triangle));
    cudaMemcpy(d_tris, h_tris, triangleCount * sizeof(Triangle), cudaMemcpyHostToDevice);

    Collection scene;
    scene.spheres = d_spheres;
    scene.sphereCount = sphereCount;
    scene.triangles = d_tris;
    scene.triangleCount = triangleCount;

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
    cudaFree(d_tris);
    delete[] h_image;
}