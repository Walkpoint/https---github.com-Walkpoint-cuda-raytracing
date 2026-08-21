#ifndef FREE_CAMERA_H
#define FREE_CAMERA_H

#include "vec3.cuh"
#include "camera.cuh"
#include "screen.h"

class freeCamera
{
public:
    CameraParams params; // 可编辑（唯一真相源）
    CameraData data;     // 由 buildCamera 生成（缓存）
    Screen &screen;      // 非拥有引用：输入来源（生命周期必须比 freeCamera 长）

    void rebuild() { data = buildCamera(params); }

    bool processKeyBoardInput(float dt);
    bool processMouseMovement(); // 右键拖动旋转视角；返回 true 表示视角发生了转动

    // 控制器绑定固定窗口：禁止拷贝
    freeCamera(const freeCamera &) = delete;
    freeCamera &operator=(const freeCamera &) = delete;

    freeCamera(CameraParams p, Screen &scr)
        : params(p), screen(scr) // 绑定外部对象，不拷贝、不拥有
    {
        rebuild();
    };
};

#endif
