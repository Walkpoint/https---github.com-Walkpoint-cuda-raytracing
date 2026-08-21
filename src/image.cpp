// 基于 stb_image 的图片解码：任意常见格式 → RGBA8。
// stb_image.h 来自 https://github.com/nothings/stb（MIT/Public Domain）

#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

#include "image.h"

#include <cstdio>

ImageData decodeImageFromMemory(const unsigned char *data, size_t size)
{
    ImageData out;
    if (!data || size == 0)
        return out;

    int w = 0, h = 0, comp = 0;
    // 强制 4 通道，一次性得到 RGBA8
    unsigned char *px = stbi_load_from_memory(data, (int)size, &w, &h, &comp, 4);
    if (!px)
    {
        std::fprintf(stderr, "[image] decode failed: %s\n", stbi_failure_reason());
        return out;
    }

    out.width = w;
    out.height = h;
    out.pixels.assign(px, px + size_t(w) * h * 4);
    stbi_image_free(px);
    return out;
}

ImageData decodeImageFromFile(const char *path)
{
    ImageData out;
    if (!path || !*path)
        return out;

    int w = 0, h = 0, comp = 0;
    unsigned char *px = stbi_load(path, &w, &h, &comp, 4);
    if (!px)
    {
        std::fprintf(stderr, "[image] failed to open %s: %s\n", path, stbi_failure_reason());
        return out;
    }

    out.width = w;
    out.height = h;
    out.pixels.assign(px, px + size_t(w) * h * 4);
    stbi_image_free(px);
    return out;
}
