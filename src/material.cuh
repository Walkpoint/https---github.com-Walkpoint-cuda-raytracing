#ifndef MATERIAL_H
#define MATERIAL_H

#include "vec3.cuh"
#include "random.cuh"
#include "hitrecord.cuh"

__device__ inline float reflectance(float cosine, float ref_idx)
{
    float r0 = (1.0f - ref_idx) / (1.0f + ref_idx);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf(1.0f - cosine, 5.0f);
}

enum MaterialType
{
    LAMBERTIAN,
    METAL,
    DIELECTRIC,
    EMISSIVE
};

struct Material
{
    MaterialType type;
    color albedo;
    float fuzz;
    float refIdx;
};

__device__ bool scatter(const Ray &rayIn, const HitRecord &rec,
                       color &attenuation, Ray &scattered, unsigned int &seed)
{
    switch (rec.hitMat->type)
    {
    case LAMBERTIAN:
    {
        vec3 scatterDir = random_cosine_direction(rec.normal, seed);
        attenuation = attenuation * rec.hitMat->albedo;
        scattered = Ray(rec.point + rec.normal * 0.001f, scatterDir);
        return true;
    }
    case METAL:
    {
        vec3 reflected = reflect(unit_vec(rayIn.direction()), rec.normal);
        vec3 scatterDir = reflected + rec.hitMat->fuzz * random_unit_vector(seed);
        attenuation = attenuation * rec.hitMat->albedo;
        scattered = Ray(rec.point + rec.normal * 0.001f, scatterDir);
        return true;
    }
    case DIELECTRIC:
    {
        attenuation = attenuation * color{1.0f, 1.0f, 1.0f};
        float ri = rec.hitMat->refIdx;
        float refraction_ratio = (rec.frontFace) ? (1.0f / ri) : ri;

        vec3 unitDir = unit_vec(rayIn.direction());
        float cos_theta = fminf(dot(-unitDir, rec.normal), 1.0f);
        float sin_theta = sqrtf(1.0f - cos_theta * cos_theta);

        bool cannot_refract = refraction_ratio * sin_theta > 1.0f;
        vec3 direction;

        if (cannot_refract || reflectance(cos_theta, ri) > random_float(seed))
            direction = reflect(unitDir, rec.normal);
        else
            direction = refract(unitDir, rec.normal, refraction_ratio);

        scattered = Ray(rec.point + rec.normal * 0.001f * (rec.frontFace ? 1.0f : -1.0f), direction);
        return true;
    }
    case EMISSIVE:
    {
        attenuation = attenuation * rec.hitMat->albedo;
        return false;
    }
    default:
        return false;
    }
}

#endif