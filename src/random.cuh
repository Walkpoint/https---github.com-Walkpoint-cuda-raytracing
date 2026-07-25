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

#endif