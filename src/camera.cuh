#ifndef CAMERA_H
#define CAMERA_H

#include "vec3.cuh"
#include "ray.cuh"
#include "math_utils.h"

// 相机朝向（yaw: 左右旋转, pitch: 上下俯仰）
__host__ __device__ inline vec3 forwardDir(float yaw, float pitch)
{
    return {cosf(pitch) * sinf(yaw), sinf(pitch), -cosf(pitch) * cosf(yaw)};
}

// 相机参数：纯数据，可编辑、可序列化（无派生状态）
struct CameraParams
{
    vec3 center{0.0f, 0.0f, 0.0f};
    vec3 lookDir{0.0f, 0.0f, -1.0f}; // 朝向（单位向量）
    float fov = 50.0f;
    float focalLength = 1.0f;
    int width = 1920, height = 1080;
    int samples = 1;
    int maxDepth = 50;
};

// 计算好的相机数据：不可变，只由 buildCamera 产生
struct CameraData
{
    vec3 center;
    vec3 lookDir, right, up;
    vec3 viewportUpperLeft;
    vec3 pixelDeltaU, pixelDeltaV;
    int maxDepth;
    int samples;
};

// 唯一入口：params → 完整的 viewport 数据（不变量不可能被打破）
__host__ __device__ inline CameraData buildCamera(const CameraParams &p)
{
    CameraData d;
    d.center = p.center;
    d.lookDir = unit_vec(p.lookDir);
    d.maxDepth = p.maxDepth;
    d.samples = p.samples;

    // 以世界 up(0,1,0) 重建正交基：避免滚转累积，视角不斜
    const vec3 worldUp{0.0f, 1.0f, 0.0f};
    d.right = unit_vec(cross(d.lookDir, worldUp));
    d.up = unit_vec(cross(d.right, d.lookDir));

    const float theta = degrees_to_radians(p.fov);
    const float aspect = float(p.width) / float(p.height);
    const float viewH = tanf(theta * 0.5f) * p.focalLength * 2.0f;
    const float viewW = aspect * viewH;

    const vec3 viewportU = d.right * viewW;
    const vec3 viewportV = d.up * viewH;

    d.pixelDeltaU = d.right * (viewW / p.width);
    d.pixelDeltaV = -d.up * (viewH / p.height);

    d.viewportUpperLeft = d.center + d.lookDir * p.focalLength
                          - viewportU * 0.5f + viewportV * 0.5f
                          + d.pixelDeltaU * 0.5f + d.pixelDeltaV * 0.5f;
    return d;
}

// 发射光线：读 CameraData（设备端可用）
__device__ __host__ inline Ray getRay(const CameraData &c, float u, float v)
{
    const vec3 target = c.viewportUpperLeft + c.pixelDeltaU * u + c.pixelDeltaV * v;
    return Ray(c.center, unit_vec(target - c.center));
}

#endif