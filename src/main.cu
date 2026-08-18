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

// 主机端随机数（固定种子，可复现）
std::mt19937 rng(20260818);
std::uniform_real_distribution<float> dist01(0.0f, 1.0f);

float random_float_host() { return dist01(rng); }
float random_float_host(float lo, float hi) { return lo + (hi - lo) * dist01(rng); }

// 绕 y 轴旋转
point3 rotate_y(const point3 &p, float cosA, float sinA)
{
    return {p.x() * cosA + p.z() * sinA, p.y(), -p.x() * sinA + p.z() * cosA};
}

// 往三角形数组里加一个绕 y 轴旋转了 yaw 的立方体（12 个三角形）
void add_cube(std::vector<Triangle> &tris, const point3 &center, float half, float yaw, const Material &mat)
{
    float cs = cosf(yaw), sn = sinf(yaw);
    auto corner = [&](float x, float y, float z) {
        return center + rotate_y(point3{x, y, z}, cs, sn);
    };
    point3 p0 = corner(-half, -half, -half);
    point3 p1 = corner( half, -half, -half);
    point3 p2 = corner( half,  half, -half);
    point3 p3 = corner(-half,  half, -half);
    point3 p4 = corner(-half, -half,  half);
    point3 p5 = corner( half, -half,  half);
    point3 p6 = corner( half,  half,  half);
    point3 p7 = corner(-half,  half,  half);

    tris.push_back(Triangle(p1, p2, p6, mat)); tris.push_back(Triangle(p1, p6, p5, mat)); // +x 面
    tris.push_back(Triangle(p0, p4, p7, mat)); tris.push_back(Triangle(p0, p7, p3, mat)); // -x 面
    tris.push_back(Triangle(p3, p7, p6, mat)); tris.push_back(Triangle(p3, p6, p2, mat)); // +y 面
    tris.push_back(Triangle(p0, p1, p5, mat)); tris.push_back(Triangle(p0, p5, p4, mat)); // -y 面
    tris.push_back(Triangle(p4, p5, p6, mat)); tris.push_back(Triangle(p4, p6, p7, mat)); // +z 面
    tris.push_back(Triangle(p1, p0, p3, mat)); tris.push_back(Triangle(p1, p3, p2, mat)); // -z 面
}

int main()
{
    std::ofstream ppm("image.ppm");

    // RTIW 封面相机：lookfrom (13,2,3)，看向原点，vfov 20°
    Camera cam(
        point3{13.0f, 2.0f, 3.0f},
        point3{0.0f, 0.0f, 0.0f} - point3{13.0f, 2.0f, 3.0f},
        vec3{0.0f, 1.0f, 0.0f},
        20.0f, 1.0f,
        width, height);
    cam.samples = 500;  // RTIW 最终渲染用 500，调试用 10
    cam.maxDepth = 50;

    std::vector<Sphere> h_spheres;
    std::vector<Triangle> h_tris;

    // 地面：两个大三角形组成 y = 0 平面（灰色 Lambertian）
    Material groundMat{LAMBERTIAN, {0.5f, 0.5f, 0.5f}};
    const float G = 60.0f;
    h_tris.push_back(Triangle(point3{-G, 0, -G}, point3{ G, 0,  G}, point3{ G, 0, -G}, groundMat));
    h_tris.push_back(Triangle(point3{-G, 0, -G}, point3{-G, 0,  G}, point3{ G, 0,  G}, groundMat));

    // 随机小球场（和 RTIW 封面一致），其中 10% 换成随机旋转的立方体
    for (int a = -11; a < 11; a++)
    {
        for (int b = -11; b < 11; b++)
        {
            float chooseMat = random_float_host();
            point3 center{a + 0.9f * random_float_host(), 0.2f, b + 0.9f * random_float_host()};

            if (length(center - point3{4.0f, 0.2f, 0.0f}) <= 0.9f)
                continue;

            Material mat;
            if (chooseMat < 0.8f) // 漫反射
            {
                color albedo{random_float_host() * random_float_host(),
                             random_float_host() * random_float_host(),
                             random_float_host() * random_float_host()};
                mat = Material{LAMBERTIAN, albedo};
            }
            else if (chooseMat < 0.95f) // 金属
            {
                color albedo{random_float_host(0.5f, 1.0f),
                             random_float_host(0.5f, 1.0f),
                             random_float_host(0.5f, 1.0f)};
                mat = Material{METAL, albedo, random_float_host(0.0f, 0.5f)};
            }
            else // 玻璃
            {
                mat = Material{DIELECTRICS, {1.0f, 1.0f, 1.0f}, 0.0f, 0.0f, 1.5f};
            }

            if (random_float_host() < 0.1f) // 10% 换成绕 y 轴随机旋转的立方体（边长 0.4）
                add_cube(h_tris, center, 0.2f, random_float_host(0.0f, 6.2831853f), mat);
            else
                h_spheres.push_back({center, 0.2f, mat});
        }
    }

    // 三个大球：玻璃 / 漫反射 / 金属
    h_spheres.push_back({point3{0.0f, 1.0f, 0.0f}, 1.0f, Material{DIELECTRICS, {1.0f, 1.0f, 1.0f}, 0.0f, 0.0f, 1.5f}});
    h_spheres.push_back({point3{-4.0f, 1.0f, 0.0f}, 1.0f, Material{LAMBERTIAN, {0.4f, 0.2f, 0.1f}}});
    h_spheres.push_back({point3{4.0f, 1.0f, 0.0f}, 1.0f, Material{METAL, {0.7f, 0.6f, 0.5f}, 0.0f}});

    int sphereCount = h_spheres.size();
    int triangleCount = h_tris.size();

    Sphere *d_spheres;
    cudaMalloc(&d_spheres, sphereCount * sizeof(Sphere));
    cudaMemcpy(d_spheres, h_spheres.data(), sphereCount * sizeof(Sphere), cudaMemcpyHostToDevice);

    Triangle *d_tris;
    cudaMalloc(&d_tris, triangleCount * sizeof(Triangle));
    cudaMemcpy(d_tris, h_tris.data(), triangleCount * sizeof(Triangle), cudaMemcpyHostToDevice);

    Collection scene;
    scene.spheres = d_spheres;
    scene.sphereCount = sphereCount;
    scene.triangles = d_tris;
    scene.triangleCount = triangleCount;

    std::cout << "spheres: " << sphereCount << ", triangles: " << triangleCount << '\n';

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