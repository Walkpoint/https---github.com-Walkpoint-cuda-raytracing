#define __host__
#define __device__

#include "freecamera.h"

bool freeCamera::processKeyBoardInput(float dt)
{
    Camera_Movement dir = screen.processKeyBoard();

    const float speed = 0.05f; // 单位/秒（乘 dt 后与帧率解耦）
    vec3 fwd = unit_vec(params.lookDir); // 前方向
    vec3 side = unit_vec(data.right);    // 右方向

    switch (dir)
    {
    case FORRWORD:
        params.center = params.center + fwd * (speed * dt);
        break;
    case BACKWARD:
        params.center = params.center - fwd * (speed * dt);
        break;
    case LEFT:
        params.center = params.center - side * (speed * dt);
        break;
    case RIGHT:
        params.center = params.center + side * (speed * dt);
        break;
    case UP:
        params.center = params.center + data.up * (speed * dt);
        break;
    case DOWN:
        params.center = params.center - data.up * (speed * dt);
        break;
    case SAVE:
    case NONE:
        return false;
    default:
        break;
    }

    // 参数变化后重建相机数据（不变量不可能被打破）
    rebuild();
    return true;
}

// 按住右键拖动鼠标旋转视角方向（yaw/pitch），并重建相机数据
bool freeCamera::processMouseMovement()
{
    double dx, dy;
    if (!screen.processMouse(dx, dy))
        return false; // 右键未按住，不旋转

    const float sensitivity = 0.002f; // 旋转灵敏度（弧度/像素），可自行调整

    // 唯一真相源 = params.lookDir：从当前朝向反推 yaw/pitch，避免状态漂移
    float yaw   = atan2f(params.lookDir.x, -params.lookDir.z);
    float pitch = asinf(fminf(fmaxf(params.lookDir.y, -1.0f), 1.0f));

    yaw += float(dx) * sensitivity;
    pitch -= float(dy) * sensitivity; // 窗口 y 向下为正，取负号：向上拖 = 抬头

    // 限制俯仰角，避免翻转到头顶
    const float pitchLimit = 1.55f; // ≈ 88.8°
    if (pitch > pitchLimit)
        pitch = pitchLimit;
    if (pitch < -pitchLimit)
        pitch = -pitchLimit;

    params.lookDir = forwardDir(yaw, pitch);

    // 参数变化后重建相机数据
    rebuild();
    return true;
}
