#ifndef VEC2_H
#define VEC2_H

#include <cmath>

struct vec2
{
    union
    {
        struct
        {
            float x, y;
        };
        float e[2];
    };

    __host__ __device__ vec2(float x, float y)
        : x(x), y(y) {};

    __host__ __device__ vec2() {}

    __host__ __device__ vec2 operator+(const vec2 &v) const
    {
        return {e[0] + v.e[0], e[1] + v.e[1]};
    }

    __host__ __device__ vec2 operator+(float v) const
    {
        return {e[0] + v, e[1] + v};
    }

    __host__ __device__ vec2 operator-(const vec2 &v) const
    {
        return {e[0] - v.e[0], e[1] - v.e[1]};
    }

    __host__ __device__ vec2 operator-(float v) const
    {
        return {e[0] - v, e[1] - v};
    }

    __host__ __device__ vec2 operator*(const vec2 &v) const
    {
        return {e[0] * v.e[0], e[1] * v.e[1]};
    }

    __host__ __device__ vec2 operator*(float t) const
    {
        return {e[0] * t, e[1] * t};
    }

    __host__ __device__ vec2 operator/(const vec2 &v) const
    {
        return {e[0] / v.e[0], e[1] / v.e[1]};
    }

    __host__ __device__ vec2 operator/(float v) const
    {
        return {e[0] / v, e[1] / v};
    }

    __host__ __device__ vec2 &operator+=(const vec2 &v)
    {
        e[0] += v.e[0];
        e[1] += v.e[1];
        return *this;
    }

    __host__ __device__ vec2 &operator+=(float v)
    {
        e[0] += v;
        e[1] += v;
        return *this;
    }

    __host__ __device__ vec2 &operator-=(const vec2 &v)
    {
        e[0] -= v.e[0];
        e[1] -= v.e[1];
        return *this;
    }

    __host__ __device__ vec2 &operator-=(float v)
    {
        e[0] -= v;
        e[1] -= v;
        return *this;
    }

    __host__ __device__ vec2 &operator*=(const vec2 &v)
    {
        e[0] *= v.e[0];
        e[1] *= v.e[1];
        return *this;
    }

    __host__ __device__ vec2 &operator*=(float t)
    {
        e[0] *= t;
        e[1] *= t;
        return *this;
    }

    __host__ __device__ vec2 &operator/=(const vec2 &v)
    {
        e[0] /= v.e[0];
        e[1] /= v.e[1];
        return *this;
    }

    __host__ __device__ vec2 &operator/=(float v)
    {
        e[0] /= v;
        e[1] /= v;
        return *this;
    }

    __host__ __device__ bool operator==(const vec2 &v) const
    {
        return e[0] == v.e[0] && e[1] == v.e[1];
    }

    __host__ __device__ bool operator!=(const vec2 &v) const
    {
        return !(*this == v);
    }
};

__host__ __device__ inline vec2 operator*(float t, const vec2 &v)
{
    return {t * v.e[0], t * v.e[1]};
}

__host__ __device__ inline vec2 operator-(float t, const vec2 &v)
{
    return {t - v.e[0], t - v.e[1]};
}

__host__ __device__ inline vec2 operator-(const vec2 &v)
{
    return {-v.e[0], -v.e[1]};
}

__host__ __device__ inline float dot(const vec2 &a, const vec2 &b)
{
    return a.e[0] * b.e[0] + a.e[1] * b.e[1];
}

__host__ __device__ inline float length_squared(const vec2 &v)
{
    return dot(v, v);
}

__host__ __device__ inline float length(const vec2 v)
{
    return std::sqrt(length_squared(v));
}

__host__ __device__ inline vec2 unit_vec(const vec2 &v)
{
    return v / length(v);
}

#endif
