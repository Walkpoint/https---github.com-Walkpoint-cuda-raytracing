#ifndef MATERIAL_H
#define MATERIAL_H

#include "vec3.cuh"
#include "random.cuh"
#include "hitrecord.cuh"

enum MaterialType
{
    LAMBERTIAN,
    METAL
};

struct Material
{
    MaterialType type;
    color albedo;
    float fuzz;
};

__device__ Ray scatter(const Ray &rayIn, const HitRecord &rec,
                       color &attenuation, unsigned int &seed)
{
    switch (rec.hitMat->type)
    {
    case LAMBERTIAN:
    {
        vec3 scatterDir = random_cosine_direction(rec.normal, seed);
        attenuation = attenuation * rec.hitMat->albedo;
        return Ray(rec.point + rec.normal * 0.001f, scatterDir);
    }
    case METAL:
    {
        vec3 reflected = reflect(unit_vec(rayIn.direction()), rec.normal);
        vec3 scatterDir = reflected + rec.hitMat->fuzz * random_unit_vector(seed);
        attenuation = attenuation * rec.hitMat->albedo;
        return Ray(rec.point + rec.normal * 0.001f, scatterDir);
    }
    default:
        return rayIn;
    }
}

#endif