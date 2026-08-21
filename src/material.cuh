#ifndef MATERIAL_H
#define MATERIAL_H

#include "vec3.cuh"
#include "ray.cuh"
#include "random.cuh"
#include "hitrecord.cuh"

enum MaterialType
{
    LAMBERTIAN,
    METAL,
    DIELECTRICS,
    EMISSIVE
};

struct Material
{
    MaterialType type;
    color albedo;
    float fuzz;
    float n;
    float ior;
    // 纹理 ID（指向 Scene::textures / 设备纹理表；-1 = 无贴图，用 albedo 纯色）
    int albedoTex = -1; // 基础色贴图
    int normalTex = -1; // 法线贴图
    int roughTex  = -1; // 粗糙度贴图
    int metalTex  = -1; // 金属度贴图
};

// Schlick 近似：入射角余弦 + 折射率比值 → 反射概率
__device__ inline float schlick(float cosine, float iorRatio)
{
    float r0 = (1.0f - iorRatio) / (1.0f + iorRatio);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf(1.0f - cosine, 5.0f);
}

__device__ inline Ray scatter(const Ray &rayIn, const HitRecord &rec,
                              const Material *materials,
                              color &attenuation, unsigned int &seed)
{
    if (rec.hitMatID < 0)
        return rayIn; // 没有材质（未命中/未设置）就不散射

    const Material &m = materials[rec.hitMatID];
    switch (m.type)
    {
    case LAMBERTIAN:
    {
        vec3 scatterDir = random_cosine_direction(rec.normal, seed);
        attenuation = attenuation * m.albedo;
        return Ray(rec.point + rec.normal * 0.001f, scatterDir, rayIn.mediumIor);
    }
    case METAL:
    {
        vec3 reflected = reflect(unit_vec(rayIn.dir), rec.normal);
        vec3 scatterDir = reflected + m.fuzz * random_unit_vector(seed);
        attenuation = attenuation * m.albedo;
        return Ray(rec.point + rec.normal * 0.001f, scatterDir, rayIn.mediumIor);
    }
    case DIELECTRICS:
    {
        vec3 dirIn = unit_vec(rayIn.dir);
        float cosTheta = dot(dirIn, rec.normal);
        float ratio = (cosTheta < 0.0f) ? (rayIn.mediumIor / m.ior)
                                        : (m.ior / rayIn.mediumIor);
        // Schlick：按反射率概率选择反射或折射，让玻璃表面有真实反光
        vec3 scatterDir = (random_float(seed) < schlick(fabsf(cosTheta), ratio))
                              ? reflect(dirIn, rec.normal)
                              : refract(dirIn, rec.normal, rayIn.mediumIor, m.ior);
        // 沿散射方向偏移起点，避免下一跳立刻再次命中球面；
        // 散射方向指向球内（进入或全反射）→ 介质为玻璃，否则回到空气
        float newIor = (dot(scatterDir, rec.normal) < 0.0f) ? m.ior : 1.0f;
        attenuation = attenuation * m.albedo;
        return Ray(rec.point + scatterDir * 0.001f, scatterDir, newIor);
    }
    default:
        return rayIn;
    }
}

#endif