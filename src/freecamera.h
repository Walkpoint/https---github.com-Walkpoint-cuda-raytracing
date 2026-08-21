#ifndef FREE_CAMERA_H
#define FREE_CAMERA_H

#include "vec3.cuh"
#include "camera.cuh"
#include "screen.h"

class freeCamera
{
public:
    Camera camera;
    Screen *openglscreen;

    float yaw = 0.0f;
    float pitch = -0.057f;

    bool processKeyBoardInput();
    bool processMouseMovement(); // 右键拖动旋转视角；返回 true 表示视角发生了转动

    freeCamera(Camera camera, Screen &screen)
        : camera(camera), openglscreen(&screen) // 绑定外部对象的地址，不拷贝
    {

    };
    ~freeCamera();
};

#endif
