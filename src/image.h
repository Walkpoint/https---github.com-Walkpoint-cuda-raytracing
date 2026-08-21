#ifndef IMAGE_H
#define IMAGE_H

#include <cstdint>
#include <vector>

// 解码后的图像：RGBA8（每像素 4 字节，R,G,B,A）
struct ImageData
{
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels; // width*height*4，行主序（第 0 行在顶部）

    bool valid() const { return width > 0 && height > 0 && pixels.size() == size_t(width) * height * 4; }
};

// 从内存解码（PNG/JPEG/BMP/TGA...）→ RGBA8；失败返回 invalid
// data/size：图片文件的原始字节（例如 .glb 里嵌入的纹理数据）
ImageData decodeImageFromMemory(const unsigned char *data, size_t size);

// 从文件解码 → RGBA8；失败返回 invalid
ImageData decodeImageFromFile(const char *path);

#endif
