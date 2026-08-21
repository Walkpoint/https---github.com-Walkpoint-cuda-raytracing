#ifndef TRANSFORM_H
#define TRANSFORM_H

// 宿主编译器（MSVC）不认 __host__/__device__，这里置空；
// nvcc 会定义 __CUDACC__，此时不展开，保持 CUDA 关键字原样
#ifndef __CUDACC__
#define __host__
#define __device__
#endif

#include "vec3.cuh"
#include <cmath>

// ===================== 四元数 =====================
// 约定：w = cos(θ/2)，(x,y,z) = 旋转轴 × sin(θ/2)
struct quat
{
    float x, y, z, w;

    __host__ __device__ quat() : x(0), y(0), z(0), w(1) {} // 单位四元数
    __host__ __device__ quat(float x, float y, float z, float w) : x(x), y(y), z(z), w(w) {}

    // Hamilton 积：组合两次旋转（先应用 q，再应用 *this）
    __host__ __device__ quat operator*(const quat &q) const
    {
        return {
            w * q.x + x * q.w + y * q.z - z * q.y,
            w * q.y - x * q.z + y * q.w + z * q.x,
            w * q.z + x * q.y - y * q.x + z * q.w,
            w * q.w - x * q.x - y * q.y - z * q.z,
        };
    }

    __host__ __device__ quat normalized() const
    {
        float n = sqrtf(x * x + y * y + z * z + w * w);
        if (n < 1e-12f)
            return quat();
        float inv = 1.0f / n;
        return {x * inv, y * inv, z * inv, w * inv};
    }

    __host__ __device__ quat conjugate() const { return {-x, -y, -z, w}; }

    // 旋转向量：q * v * q⁻¹（要求 q 为单位四元数）
    __host__ __device__ vec3 rotate(const vec3 &v) const
    {
        quat qv(v.x, v.y, v.z, 0.0f); // v 看成纯四元数
        quat r = (*this * qv) * conjugate();
        return {r.x, r.y, r.z};
    }
};

// 轴角 → 四元数（axis 应为单位向量，angle 弧度）
__host__ __device__ inline quat quatFromAxisAngle(const vec3 &axis, float angle)
{
    float s = sinf(angle * 0.5f);
    return {axis.x * s, axis.y * s, axis.z * s, cosf(angle * 0.5f)};
}

// ===================== 4x4 矩阵 =====================
// 存储：列主序（同 GLM / OpenGL / glTF），m[col*4 + row]
//   col0 = 变换后的 X 轴；col1 = Y；col2 = Z；col3 = 平移
struct mat4
{
    float m[16];

    __host__ __device__ mat4() { identity(); }

    __host__ __device__ mat4 &identity()
    {
        for (int i = 0; i < 16; i++)
            m[i] = 0.0f;
        m[0] = m[5] = m[10] = m[15] = 1.0f;
        return *this;
    }

    // 矩阵乘法：C = A * B（先应用 B，再应用 A）
    __host__ __device__ mat4 operator*(const mat4 &b) const
    {
        mat4 c;
        for (int col = 0; col < 4; col++)
        {
            for (int row = 0; row < 4; row++)
            {
                float s = 0.0f;
                for (int k = 0; k < 4; k++)
                    s += m[k * 4 + row] * b.m[col * 4 + k];
                c.m[col * 4 + row] = s;
            }
        }
        return c;
    }

    // 便捷访问：m(col, row)，列/行 0..3（同 GLM 手感）
    __host__ __device__ float &operator()(int col, int row) { return m[col * 4 + row]; }
    __host__ __device__ float const &operator()(int col, int row) const { return m[col * 4 + row]; }

    // 便捷：M * v 等价 transformPoint(v)
    __host__ __device__ vec3 operator*(const vec3 &v) const { return transformPoint(v); }

    // 变换点（w=1，带平移）
    __host__ __device__ vec3 transformPoint(const vec3 &v) const
    {
        return {
            m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12],
            m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13],
            m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14],
        };
    }

    // 变换方向（w=0，无平移）
    __host__ __device__ vec3 transformDir(const vec3 &v) const
    {
        return {
            m[0] * v.x + m[4] * v.y + m[8] * v.z,
            m[1] * v.x + m[5] * v.y + m[9] * v.z,
            m[2] * v.x + m[6] * v.y + m[10] * v.z,
        };
    }

    __host__ __device__ mat4 transposed() const
    {
        mat4 t;
        for (int col = 0; col < 4; col++)
            for (int row = 0; row < 4; row++)
                t.m[col * 4 + row] = m[row * 4 + col];
        return t;
    }

    // 一般 4x4 逆（余子式法），供将来 worldToLocal 用
    __host__ __device__ mat4 inverse() const
    {
        const float *a = m;
        mat4 inv;
        inv.m[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
        inv.m[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
        inv.m[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
        inv.m[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];

        inv.m[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
        inv.m[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
        inv.m[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
        inv.m[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];

        inv.m[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
        inv.m[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
        inv.m[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
        inv.m[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];

        inv.m[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
        inv.m[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
        inv.m[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
        inv.m[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];

        float det = a[0] * inv.m[0] + a[1] * inv.m[4] + a[2] * inv.m[8] + a[3] * inv.m[12];
        float invDet = (det != 0.0f) ? 1.0f / det : 0.0f;
        for (int i = 0; i < 16; i++)
            inv.m[i] *= invDet;
        return inv;
    }
};

// 平移矩阵
__host__ __device__ inline mat4 mat4Translate(const vec3 &t)
{
    mat4 r;
    r.m[12] = t.x;
    r.m[13] = t.y;
    r.m[14] = t.z;
    return r;
}

// 缩放矩阵
__host__ __device__ inline mat4 mat4Scale(const vec3 &s)
{
    mat4 r;
    r.m[0] = s.x;
    r.m[5] = s.y;
    r.m[10] = s.z;
    return r;
}

// 四元数 → 旋转矩阵（列主序）
__host__ __device__ inline mat4 quatToMat4(const quat &q)
{
    quat n = q.normalized();
    float x = n.x, y = n.y, z = n.z, w = n.w;
    mat4 r;
    r.m[0] = 1.0f - 2.0f * (y * y + z * z);
    r.m[1] = 2.0f * (x * y + z * w);
    r.m[2] = 2.0f * (x * z - y * w);
    r.m[3] = 0.0f;

    r.m[4] = 2.0f * (x * y - z * w);
    r.m[5] = 1.0f - 2.0f * (x * x + z * z);
    r.m[6] = 2.0f * (y * z + x * w);
    r.m[7] = 0.0f;

    r.m[8] = 2.0f * (x * z + y * w);
    r.m[9] = 2.0f * (y * z - x * w);
    r.m[10] = 1.0f - 2.0f * (x * x + y * y);
    r.m[11] = 0.0f;

    r.m[12] = 0.0f;
    r.m[13] = 0.0f;
    r.m[14] = 0.0f;
    r.m[15] = 1.0f;
    return r;
}

// 旋转矩阵（轴角）
__host__ __device__ inline mat4 mat4Rotate(const vec3 &axis, float angle)
{
    return quatToMat4(quatFromAxisAngle(axis, angle));
}

// ===================== Transform（SRT 组合） =====================
struct Transform
{
    vec3 position{0, 0, 0};
    quat rotation; // 单位四元数（默认恒等）
    vec3 scale{1, 1, 1};

    // 组合成 4x4：T * R * S
    __host__ __device__ mat4 toMat4() const
    {
        mat4 r = quatToMat4(rotation);
        // 应用缩放（缩放旋转矩阵的列 0/1/2）
        r.m[0] *= scale.x;
        r.m[1] *= scale.x;
        r.m[2] *= scale.x;
        r.m[4] *= scale.y;
        r.m[5] *= scale.y;
        r.m[6] *= scale.y;
        r.m[8] *= scale.z;
        r.m[9] *= scale.z;
        r.m[10] *= scale.z;
        // 平移
        r.m[12] = position.x;
        r.m[13] = position.y;
        r.m[14] = position.z;
        return r;
    }
};

#endif