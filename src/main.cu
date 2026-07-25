#include <iostream>
#include <fstream>
#include <cmath>

#include "vec3.cuh"
#include "math_utils.h"
#include "random.cuh"
#include "camera.cuh"
#include "sphere.cuh"

const int width = 800, height = 600;

__constant__ Sphere d_sphere;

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

__global__ void render(vec3 *image, size_t pitch, Camera cam)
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
        HitRecord rec;

        color attenuation = {1, 1, 1};
        for (int i = 0; i < cam.maxDepth; i++)
        {
            if (d_sphere.hit(r, 0.001f, 1e30f, rec))
            {
                vec3 scatterDir = rec.normal + random_unit_vector(seed);

                if (scatterDir.x() < 1e-8f && scatterDir.x() > -1e-8f &&
                    scatterDir.y() < 1e-8f && scatterDir.y() > -1e-8f &&
                    scatterDir.z() < 1e-8f && scatterDir.z() > -1e-8f)
                    scatterDir = rec.normal;

                r = Ray(rec.point + rec.normal * 0.001f, scatterDir);
                attenuation = attenuation * d_sphere.albedo;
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
    cam.samples = 50;

    Sphere sphere = {point3{2.0f, 0.0f, 0.0f}, 0.5f, {0.5, 0.5, 0.5}};
    cudaMemcpyToSymbol(d_sphere, &sphere, sizeof(Sphere));

    cudaMallocPitch(&d_image, &pitch, width * sizeof(vec3), height);

    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);
    render<<<grid, block>>>(d_image, pitch, cam);
    cudaDeviceSynchronize();

    h_image = new vec3[width * height];
    cudaMemcpy2D(h_image, width * sizeof(vec3),
                 d_image, pitch,
                 width * sizeof(vec3), height,
                 cudaMemcpyDeviceToHost);

    write_file(ppm, h_image, width, height, cam);

    cudaFree(d_image);
    delete[] h_image;
}