#define __host__
#define __device__

#include "freecamera.h"

bool freeCamera::processKeyBoardInput()
{
    Camera_Movement dir = openglscreen->processKeyBoard();

    const float speed = 0.05f;
    vec3 fwd = unit_vec(camera.lookAt); // 前方向
    vec3 side = unit_vec(camera.right); // 右方向

    vec3 &center = camera.center;
    vec3 &up = camera.up;


    switch (dir)
    {
    case FORRWORD:
        center = center + fwd * speed;
        break;
    case BACKWARD:
        center = center - fwd * speed;
        break;
    case LEFT:
        center = center - side * speed;
        break;
    case RIGHT:
        center = center + side * speed;
        break;
    case UP:
        center = center + up * speed;
        break;
    case DOWN:
        center = center - up * speed;
        break;
    case SAVE:
    case NONE:
        return false;
    default:
        break;
    }

    // 相机位置变化后重算视口缓存（否则画面会扭曲，视线不随相机移动）
    camera.update();
    return true;
}

// 按住右键拖动鼠标旋转视角方向（yaw/pitch），并重建相机正交基
bool freeCamera::processMouseMovement()
{
    double dx, dy;
    if (!openglscreen->processMouse(dx, dy))
        return false; // 右键未按住，不旋转

    const float sensitivity = 0.002f; // 旋转灵敏度（弧度/像素），可自行调整

    yaw += float(dx) * sensitivity;
    pitch -= float(dy) * sensitivity; // 窗口 y 向下为正，取负号：向上拖 = 抬头

    // 限制俯仰角，避免翻转到头顶
    const float pitchLimit = 1.55f; // ≈ 88.8°
    if (pitch > pitchLimit)
        pitch = pitchLimit;
    if (pitch < -pitchLimit)
        pitch = -pitchLimit;

    // 与 main 中 forwardDir 相同的朝向公式：由 yaw/pitch 重建视线方向
    camera.lookAt = {cosf(pitch) * sinf(yaw), sinf(pitch), -cosf(pitch) * cosf(yaw)};

    // 重建 right/up 并重算视口缓存（同键盘移动后的处理）
    camera.update();
    return true;
}

freeCamera::~freeCamera()
{
    openglscreen = nullptr;
}
