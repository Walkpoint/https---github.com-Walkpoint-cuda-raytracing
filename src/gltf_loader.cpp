// 用 Assimp 加载模型（.gltf/.glb/.obj...）→ 填入 Scene（节点层级 + mesh + 材质）。
// 注意：glTF 单位是「米」、右手 Y-up——和本引擎一致，无需坐标转换；
//       Blender 默认 1 单位 = 1 米，导出 glTF 通常 1:1，若尺寸不符用 loadModel 的 scale 调。

#include "gltf_loader.h"
#include "transform.h"
#include "image.h"

#include <iostream>
#include <cmath>
#include <string>
#include <cstdlib>
#include <utility>
#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>

// 取模型文件所在目录（外部贴图是相对模型路径的）
static std::string baseDirOf(const char *path)
{
    std::string p(path ? path : "");
    size_t pos = p.find_last_of("/\\");
    return (pos == std::string::npos) ? std::string() : p.substr(0, pos + 1);
}

// 从 aiScene 解析一张贴图：路径以 *N 开头 = 嵌入式纹理，否则为外部文件
// 成功 → 解码成 ImageData 存入 scene.textures，返回纹理 ID；失败返回 -1
static int addTexture(const aiScene *as, const aiString &path, const std::string &baseDir, Scene &scene)
{
    ImageData img;
    if (path.C_Str()[0] == '*')
    {
        int idx = std::atoi(path.C_Str() + 1);
        if (!as || idx < 0 || idx >= (int)as->mNumTextures)
            return -1;
        const aiTexture *tex = as->mTextures[idx];
        if (tex->mHeight == 0)
        {
            // 压缩格式（PNG/JPEG...）：pcData 是原始字节，长度 = mWidth
            img = decodeImageFromMemory((const unsigned char *)tex->pcData, tex->mWidth);
        }
        else
        {
            // 未压缩 RGBA：直接拷
            img.width = tex->mWidth;
            img.height = tex->mHeight;
            img.pixels.assign((const uint8_t *)tex->pcData,
                              (const uint8_t *)tex->pcData + size_t(tex->mWidth) * tex->mHeight * 4);
        }
    }
    else
    {
        img = decodeImageFromFile((baseDir + path.C_Str()).c_str());
    }

    if (!img.valid())
        return -1;

    int id = (int)scene.textures.size();
    scene.textures.push_back(std::move(img));
    return id;
}

// aiMaterial → 我们的 Material（简化 PBR 映射；metallic 高 → METAL）
// 贴图：基础色/法线/粗糙度/金属度 → 解码并挂上纹理 ID
static Material aiToMaterial(const aiMaterial *mat, const aiScene *as, const std::string &baseDir, Scene &scene)
{
    Material m;
    m.type = LAMBERTIAN;
    m.albedo = {0.8f, 0.8f, 0.8f};
    m.fuzz = 0.0f;
    m.n = 1.0f;
    m.ior = 1.0f;

    aiColor4D base(1, 1, 1, 1);
    if (mat->Get(AI_MATKEY_BASE_COLOR, base) == AI_SUCCESS)
        m.albedo = {base.r, base.g, base.b};

    float metallic = 0.0f, rough = 0.5f;
    mat->Get(AI_MATKEY_METALLIC_FACTOR, metallic);
    mat->Get(AI_MATKEY_ROUGHNESS_FACTOR, rough);

    // 贴图槽：基础色 / 法线 / 粗糙度 / 金属度（只有存在才解码挂 ID）
    aiString texPath;
    if (mat->GetTexture(aiTextureType_BASE_COLOR, 0, &texPath) == AI_SUCCESS)
        m.albedoTex = addTexture(as, texPath, baseDir, scene);
    if (mat->GetTexture(aiTextureType_NORMALS, 0, &texPath) == AI_SUCCESS)
        m.normalTex = addTexture(as, texPath, baseDir, scene);
    if (mat->GetTexture(aiTextureType_METALNESS, 0, &texPath) == AI_SUCCESS)
        m.metalTex = addTexture(as, texPath, baseDir, scene);
    if (mat->GetTexture(aiTextureType_DIFFUSE_ROUGHNESS, 0, &texPath) == AI_SUCCESS)
        m.roughTex = addTexture(as, texPath, baseDir, scene);

    if (metallic > 0.3f)
    {
        m.type = METAL;
        m.fuzz = rough * 0.2f; // 粗糙度 → 金属模糊
    }
    return m;
}
// assimp 4x4（行主序）→ 我们的列主序 mat4
static mat4 aiToMat4(const aiMatrix4x4 &m)
{
    mat4 r;
    r.m[0] = m.a1;  r.m[1] = m.b1;  r.m[2] = m.c1;  r.m[3] = m.d1;
    r.m[4] = m.a2;  r.m[5] = m.b2;  r.m[6] = m.c2;  r.m[7] = m.d2;
    r.m[8] = m.a3;  r.m[9] = m.b3;  r.m[10] = m.c3; r.m[11] = m.d3;
    r.m[12] = m.a4; r.m[13] = m.b4; r.m[14] = m.c4; r.m[15] = m.d4;
    return r;
}

// 旋转矩阵（3x3 部分）→ 四元数（标准算法）
static quat quatFromMat3(const mat4 &m)
{
    float m00 = m.m[0], m10 = m.m[1], m20 = m.m[2];
    float m01 = m.m[4], m11 = m.m[5], m21 = m.m[6];
    float m02 = m.m[8], m12 = m.m[9], m22 = m.m[10];

    float tr = m00 + m11 + m22;
    quat q;
    if (tr > 0.0f)
    {
        float s = sqrtf(tr + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    }
    else if (m00 > m11 && m00 > m22)
    {
        float s = sqrtf(1.0f + m00 - m11 - m22) * 2.0f;
        q.w = (m21 - m12) / s;
        q.x = 0.25f * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    }
    else if (m11 > m22)
    {
        float s = sqrtf(1.0f + m11 - m00 - m22) * 2.0f;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25f * s;
        q.z = (m12 + m21) / s;
    }
    else
    {
        float s = sqrtf(1.0f + m22 - m00 - m11) * 2.0f;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25f * s;
    }
    return q.normalized();
}

// assimp 4x4 → Transform（拆 SRT：平移 / 各列长度=缩放 / 归一化列=旋转）
static Transform aiToTransform(const aiMatrix4x4 &m)
{
    mat4 M = aiToMat4(m);
    Transform t;
    t.position = {M.m[12], M.m[13], M.m[14]};

    vec3 c0 = {M.m[0], M.m[1], M.m[2]};
    vec3 c1 = {M.m[4], M.m[5], M.m[6]};
    vec3 c2 = {M.m[8], M.m[9], M.m[10]};
    t.scale = {length(c0), length(c1), length(c2)};

    auto norm = [](vec3 c, float s) -> vec3
    { return (s > 1e-6f) ? c / s : vec3{0, 0, 0}; };
    vec3 r0 = norm(c0, t.scale.x);
    vec3 r1 = norm(c1, t.scale.y);
    vec3 r2 = norm(c2, t.scale.z);
    if (length(r0) < 0.5f) r0 = {1, 0, 0};
    if (length(r1) < 0.5f) r1 = {0, 1, 0};
    if (length(r2) < 0.5f) r2 = {0, 0, 1};

    mat4 R;
    R.m[0] = r0.x; R.m[1] = r0.y; R.m[2] = r0.z;
    R.m[4] = r1.x; R.m[5] = r1.y; R.m[6] = r1.z;
    R.m[8] = r2.x; R.m[9] = r2.y; R.m[10] = r2.z;
    t.rotation = quatFromMat3(R);
    return t;
}

// aiMaterial → 我们的 Material（简化 PBR 映射：metallic 高 → METAL，否则 LAMBERTIAN）
static Material aiToMaterial(const aiMaterial *mat)
{
    Material m;
    m.type = LAMBERTIAN;
    m.albedo = {0.8f, 0.8f, 0.8f};
    m.fuzz = 0.0f;
    m.n = 1.0f;
    m.ior = 1.0f;

    aiColor4D base(1, 1, 1, 1);
    if (mat->Get(AI_MATKEY_BASE_COLOR, base) == AI_SUCCESS)
        m.albedo = {base.r, base.g, base.b};

    float metallic = 0.0f, rough = 0.5f;
    mat->Get(AI_MATKEY_METALLIC_FACTOR, metallic);
    mat->Get(AI_MATKEY_ROUGHNESS_FACTOR, rough);

    if (metallic > 0.3f)
    {
        m.type = METAL;
        m.fuzz = rough * 0.2f; // 粗糙度 → 金属模糊
    }
    return m;
}

// aiMesh → 我们的 mesh 资产
static int32_t addMesh(const aiScene *as, unsigned meshIndex,
                       Scene &scene, const std::vector<int> &matCache)
{
    const aiMesh *am = as->mMeshes[meshIndex];
    mesh m;

    for (unsigned v = 0; v < am->mNumVertices; v++)
    {
        const aiVector3D &p = am->mVertices[v];
        m.positions.push_back({p.x, p.y, p.z});
        if (am->mNormals)
            m.normals.push_back({am->mNormals[v].x, am->mNormals[v].y, am->mNormals[v].z});
        if (am->mTextureCoords[0])
            m.uvs.push_back({am->mTextureCoords[0][v].x, am->mTextureCoords[0][v].y});
    }
    for (unsigned f = 0; f < am->mNumFaces; f++)
    {
        const aiFace &face = am->mFaces[f];
        if (face.mNumIndices != 3)
            continue;
        m.indices.push_back(face.mIndices[0]);
        m.indices.push_back(face.mIndices[1]);
        m.indices.push_back(face.mIndices[2]);
    }

    int matId = (am->mMaterialIndex < matCache.size()) ? matCache[am->mMaterialIndex] : 0;
    m.primitives.push_back({0, (uint32_t)m.indices.size(), matId});

    scene.meshes.push_back(std::move(m));
    return (int32_t)(scene.meshes.size() - 1);
}

// 递归：aiNode → sceneNode
static int32_t buildNode(Scene &scene, const aiScene *as, int32_t parent,
                         const aiNode *ai, const std::vector<int> &matCache)
{
    sceneNode n;
    n.parent = parent;
    n.local = aiToTransform(ai->mTransformation);
    scene.nodes.push_back(n);
    int32_t myIdx = (int32_t)scene.nodes.size() - 1;
    if (parent >= 0)
        scene.nodes[parent].children.push_back(myIdx);

    // 一个节点可能引用多个 mesh：第一个挂本身，其余生成子节点
    for (unsigned i = 0; i < ai->mNumMeshes; i++)
    {
        int32_t meshId = addMesh(as, ai->mMeshes[i], scene, matCache);
        if (i == 0)
            scene.nodes[myIdx].meshID = meshId;
        else
        {
            sceneNode sub;
            sub.parent = myIdx;
            sub.meshID = meshId;
            scene.nodes.push_back(sub);
            scene.nodes[myIdx].children.push_back((int32_t)scene.nodes.size() - 1);
        }
    }

    for (unsigned c = 0; c < ai->mNumChildren; c++)
        buildNode(scene, as, myIdx, ai->mChildren[c], matCache);

    return myIdx;
}

int32_t loadModel(const char *path, Scene &scene, float scale)
{
    Assimp::Importer importer;
    const aiScene *as = importer.ReadFile(
        path, aiProcess_Triangulate | aiProcess_JoinIdenticalVertices | aiProcess_GenNormals);
    if (!as || !as->mRootNode || (as->mFlags & AI_SCENE_FLAGS_INCOMPLETE))
    {
        std::cerr << "[gltf] assimp error: " << importer.GetErrorString() << std::endl;
        return -1;
    }

    // 材质表
    std::vector<int> matCache(as->mNumMaterials, 0);
    std::string baseDir = baseDirOf(path);
    for (unsigned i = 0; i < as->mNumMaterials; i++)
    {
        int id = (int)scene.materials.size();
        scene.materials.push_back(aiToMaterial(as->mMaterials[i], as, baseDir, scene));
        matCache[i] = id;
    }

    // 确保世界根存在；文件根挂到它下面
    if (scene.nodes.empty())
        scene.nodes.push_back({});
    int32_t root = buildNode(scene, as, 0, as->mRootNode, matCache);

    // 整体缩放（glTF 单位是米；模型太大/太小用这个调）
    if (scale != 1.0f && root >= 0)
    {
        scene.nodes[root].local.scale.x *= scale;
        scene.nodes[root].local.scale.y *= scale;
        scene.nodes[root].local.scale.z *= scale;
    }
    return root;
}
