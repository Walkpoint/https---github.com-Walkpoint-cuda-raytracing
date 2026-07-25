#ifndef CAMERA_H
#define CAMERA_H

#include "vec3.cuh"
#include "ray.cuh"
#include "math_utils.h"

class Camera
{
public:
    point3 center;
    int paintWidth, paintHeight;
    float focalLength;
    float fov;
    int samples;
    int maxDepth;
    vec3 viewportUpperLeft;

    Camera(vec3 origin, vec3 lookAt, vec3 up,
           float fov, float focalLength,
           int paintWidth, int paintHeight)
        : center(origin), lookAt(lookAt), up(up),
          fov(fov), focalLength(focalLength),
          paintWidth(paintWidth), paintHeight(paintHeight),
          samples(1), maxDepth(50)
    {
        aspect_ratio = float(paintWidth) / float(paintHeight);
        theta = degrees_to_radians(fov);

        lookAt = unit_vec(lookAt);
        right = unit_vec(cross(lookAt, up));
        up = unit_vec(cross(right, lookAt));

        viewHeight = tan(theta / 2) * focalLength * 2;
        viewWidth = aspect_ratio * viewHeight;

        viewportU = right * viewWidth;
        viewportV = up * viewHeight;

        pixelDeltaU = right * (viewWidth / paintWidth);
        pixelDeltaV = -up * (viewHeight / paintHeight);

        viewportUpperLeft = origin + lookAt * focalLength -
                            viewportU * 0.5f + viewportV * 0.5f +
                            pixelDeltaU * 0.5f + pixelDeltaV * 0.5f;
    }

    __device__ Ray getRay(float u, float v) const
    {
        vec3 rayDirection = viewportUpperLeft + pixelDeltaU * u + pixelDeltaV * v;
        return Ray(center, unit_vec(rayDirection - center));
    }

private:
    vec3 lookAt;
    vec3 up;
    vec3 right;
    float theta;
    float aspect_ratio;

    float viewHeight, viewWidth;
    vec3 pixelDeltaU, pixelDeltaV;
    vec3 viewportU, viewportV;
};

#endif