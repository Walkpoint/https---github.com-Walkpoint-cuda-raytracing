#ifndef VEC3_H
#define VEC3_H

#include <cmath>

struct vec3
{
    float e[3];

    __host__ __device__ float x() const { return e[0]; }
    __host__ __device__ float y() const { return e[1]; }
    __host__ __device__ float z() const { return e[2]; }

    __host__ __device__ vec3 operator+(const vec3 &v) const
    {
        return {e[0] + v.e[0], e[1] + v.e[1], e[2] + v.e[2]};
    }

    __host__ __device__ vec3 operator+(float v) const
    {
        return {e[0] + v, e[1] + v, e[2] + v};
    }

    __host__ __device__ vec3 operator-(const vec3 &v) const
    {
        return {e[0] - v.e[0], e[1] - v.e[1], e[2] - v.e[2]};
    }

    __host__ __device__ vec3 operator-(float v) const
    {
        return {e[0] - v, e[1] - v, e[2] - v};
    }

    __host__ __device__ vec3 operator*(const vec3 &v) const
    {
        return {e[0] * v.e[0], e[1] * v.e[1], e[2] * v.e[2]};
    }

    __host__ __device__ vec3 operator*(float t) const
    {
        return {e[0] * t, e[1] * t, e[2] * t};
    }

    __host__ __device__ vec3 operator/(const vec3 &v) const
    {
        return {e[0] / v.e[0], e[1] / v.e[1], e[2] / v.e[2]};
    }

    __host__ __device__ vec3 operator/(float v) const
    {
        return {e[0] / v, e[1] / v, e[2] / v};
    }
};

__host__ __device__ inline vec3 operator*(float t, const vec3 &v)
{
    return {t * v.e[0], t * v.e[1], t * v.e[2]};
}

__host__ __device__ inline vec3 operator-(float t, const vec3 &v)
{
    return {t - v.e[0], t - v.e[1], t - v.e[2]};
}

__host__ __device__ inline vec3 operator-(const vec3 &v)
{
    return {-v.e[0], -v.e[1], -v.e[2]};
}

__host__ __device__ inline float dot(const vec3 &a, const vec3 &b)
{
    return a.e[0] * b.e[0] + a.e[1] * b.e[1] + a.e[2] * b.e[2];
}

__host__ __device__ inline vec3 unit_vec(const vec3 &v)
{
    return v / sqrtf(dot(v, v));
}

__host__ __device__ inline vec3 cross(const vec3 &a, const vec3 &b)
{
    return {a.e[1] * b.e[2] - a.e[2] * b.e[1],
            a.e[2] * b.e[0] - a.e[0] * b.e[2],
            a.e[0] * b.e[1] - a.e[1] * b.e[0]};
}

__host__ __device__ inline vec3 reflect(const vec3 &v, const vec3 &n)
{
    return v - 2.0f * dot(v, n) * n;
}

__host__ __device__ inline vec3 refract(const vec3 &uv, const vec3 &n,
                                        float etai_over_etat)
{
    float cos_theta = fminf(dot(-uv, n), 1.0f);
    vec3 r_out_perp = etai_over_etat * (uv + cos_theta * n);
    vec3 r_out_parallel = -sqrtf(fabsf(1.0f - dot(r_out_perp, r_out_perp))) * n;
    return r_out_perp + r_out_parallel;
}

typedef vec3 point3;
typedef vec3 color;

#endif