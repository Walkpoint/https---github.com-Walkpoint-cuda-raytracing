#ifndef VEC3_H
#define VEC3_H

#include <cmath>

struct vec3
{
    union
    {
        struct
        {
            float x, y, z;
        };
        float e[3];
    };

    __host__ __device__ vec3(float x, float y, float z)
        : x(x), y(y), z(z) {};

    __host__ __device__ vec3() {}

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

    __host__ __device__ vec3 &operator+=(const vec3 &v)
    {
        e[0] += v.e[0];
        e[1] += v.e[1];
        e[2] += v.e[2];
        return *this;
    }

    __host__ __device__ vec3 &operator+=(float v)
    {
        e[0] += v;
        e[1] += v;
        e[2] += v;
        return *this;
    }

    __host__ __device__ vec3 &operator-=(const vec3 &v)
    {
        e[0] -= v.e[0];
        e[1] -= v.e[1];
        e[2] -= v.e[2];
        return *this;
    }

    __host__ __device__ vec3 &operator-=(float v)
    {
        e[0] -= v;
        e[1] -= v;
        e[2] -= v;
        return *this;
    }

    __host__ __device__ vec3 &operator*=(const vec3 &v)
    {
        e[0] *= v.e[0];
        e[1] *= v.e[1];
        e[2] *= v.e[2];
        return *this;
    }

    __host__ __device__ vec3 &operator*=(float t)
    {
        e[0] *= t;
        e[1] *= t;
        e[2] *= t;
        return *this;
    }

    __host__ __device__ vec3 &operator/=(const vec3 &v)
    {
        e[0] /= v.e[0];
        e[1] /= v.e[1];
        e[2] /= v.e[2];
        return *this;
    }

    __host__ __device__ vec3 &operator/=(float v)
    {
        e[0] /= v;
        e[1] /= v;
        e[2] /= v;
        return *this;
    }

    __host__ __device__ bool operator==(const vec3 &v) const
    {
        return e[0] == v.e[0] && e[1] == v.e[1] && e[2] == v.e[2];
    }

    __host__ __device__ bool operator!=(const vec3 &v) const
    {
        return !(*this == v);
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

__host__ __device__ inline float length_squared(const vec3 &v)
{
    return dot(v, v);
}

__host__ __device__ inline float length(const vec3 v)
{
    return std::sqrt(length_squared(v));
}

__host__ __device__ inline vec3 reflect(const vec3 &v, const vec3 &n)
{
    return v - 2.0f * dot(v, n) * n;
}

__host__ __device__ inline vec3 refract(const vec3 &v, const vec3 &n, float n1, float n2)
{
    float cos_theta1 = dot(v, n);
    vec3 normal;
    float eta;
    if (cos_theta1 < 0)
    {
        normal = n;
        cos_theta1 = -cos_theta1;
        eta = n1 / n2;
    }
    else
    {
        normal = -n;
        cos_theta1 = cos_theta1;
        eta = n2 / n1;
    }

    float sin_theta2 = std::sqrtf(eta * eta * (1.0f - cos_theta1 * cos_theta1));
    if (sin_theta2 > 1.0f - 1e-6f)
        return reflect(v, normal);

    float cos_theta2 = std::sqrtf(1.0f - sin_theta2 * sin_theta2);
    return eta * v + (eta * cos_theta1 - cos_theta2) * normal;
}

__host__ __device__ inline float det(const vec3 &a, const vec3 &b, const vec3 &c)
{
    return dot(a, cross(b, c));
}

typedef vec3 point3;
typedef vec3 color;

#endif