#ifndef CAMERA_H
#define CAMERA_H

#include "vec3.cuh"
#include "ray.cuh"
#include "math_utils.h"

class Camera
{
public:
    vec3 center;
    int paintWidth, paintHeight;
    float focalLength;
    float fov;
    int samples;
    int maxDepth;
    vec3 viewportUpperLeft;

    vec3 lookAt;
    vec3 up;
    vec3 right;

    __device__ __host__ void update()
    {
        aspect_ratio = float(paintWidth) / float(paintHeight);
        theta = degrees_to_radians(fov);

        lookAt = unit_vec(lookAt);
        // 以世界 up(0,1,0) 为基准重建 right/up：
        // 不要沿用上一次的 up 成员，否则旋转时滚转误差逐帧累积，视角会越转越歪（斜了）
        const vec3 worldUp{0.0f, 1.0f, 0.0f};
        right = unit_vec(cross(lookAt, worldUp));
        up = unit_vec(cross(right, lookAt));

        viewHeight = tan(theta / 2) * focalLength * 2;
        viewWidth = aspect_ratio * viewHeight;

        viewportU = right * viewWidth;
        viewportV = up * viewHeight;

        pixelDeltaU = right * (viewWidth / paintWidth);
        pixelDeltaV = -up * (viewHeight / paintHeight);

        viewportUpperLeft = center + lookAt * focalLength -
                            viewportU * 0.5f + viewportV * 0.5f +
                            pixelDeltaU * 0.5f + pixelDeltaV * 0.5f;
    }

    Camera(vec3 center, vec3 lookAt, vec3 up,
           float fov, float focalLength,
           int paintWidth, int paintHeight)
        : center(center), lookAt(lookAt), up(up),
          fov(fov), focalLength(focalLength),
          paintWidth(paintWidth), paintHeight(paintHeight),
          samples(1), maxDepth(50)
    {
        update();
    }

    __device__ __host__ Ray getRay(float u, float v) const
    {
        // 视口缓存由 update() 在相机移动后（主机端）重算，这里只读缓存，不再逐光线重算
        vec3 rayDirection = viewportUpperLeft + pixelDeltaU * u + pixelDeltaV * v;
        return Ray(center, unit_vec(rayDirection - center));
    }

private:
    float theta;
    float aspect_ratio;

    float viewHeight, viewWidth;
    vec3 pixelDeltaU, pixelDeltaV;
    vec3 viewportU, viewportV;
};

#endif