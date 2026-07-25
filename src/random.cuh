#ifndef RANDOM_H
#define RANDOM_H

#include "vec3.cuh"

__device__ inline unsigned int pcg_hash(unsigned int &seed)
{
    unsigned int state = seed;
    seed = seed * 747796405u + 2891336453u;
    unsigned int word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ inline float random_float(unsigned int &seed)
{
    return float(pcg_hash(seed)) / float(0xFFFFFFFFu);
}

__device__ inline vec3 random_unit_vector(unsigned int &seed)
{
    float theta = 2.0f * 3.1415926535f * random_float(seed);
    float phi   = acosf(2.0f * random_float(seed) - 1.0f);
    float sinPhi = sinf(phi);
    return {sinPhi * cosf(theta), cosf(phi), sinPhi * sinf(theta)};
}

__device__ inline vec3 random_cosine_direction(const vec3& normal, unsigned int& seed)
{
    float r1 = random_float(seed);
    float r2 = random_float(seed);

    float phi = 2.0f * 3.1415926535f * r1;
    float cosTheta = sqrtf(1.0f - r2);
    float sinTheta = sqrtf(r2);

    vec3 localDir = {cosf(phi) * sinTheta, sinf(phi) * sinTheta, cosTheta};

    vec3 w = normal;
    vec3 a = (fabsf(w.x()) > 0.9f) ? vec3{0, 1, 0} : vec3{1, 0, 0};
    vec3 v = unit_vec(cross(w, a));
    vec3 u = cross(w, v);

    return localDir.x() * u + localDir.y() * v + localDir.z() * w;
}

#endif