#ifndef SCREEN_H
#define SCREEN_H

#include <iostream>

#include "shader/shader.h"
#include "GLFW/glfw3.h"

#include "glad/glad.h"
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

// 键盘/输入枚举：属于输入设备，放在 Screen 中定义
// （freecamera.h 通过 include screen.h 也能用到）
enum Camera_Movement
{
    FORRWORD,
    BACKWARD,
    LEFT,
    RIGHT,
    UP,
    DOWN,
    SAVE,
    NONE
};

class Screen
{
private:
    GLFWwindow *window;
    Shader *openglShader;
    GLuint s_vao = 0, s_vbo = 0;
    GLuint tex;
    cudaGraphicsResource *cudaTex = nullptr;

    // 鼠标视角拖动：记录上一帧光标位置，用于计算位移增量
    double lastMouseX = 0.0, lastMouseY = 0.0;
    bool firstMouse = true;

public:
    // 纹理和 CUDA 资源都由 Screen 内部创建/管理；外部只需把渲染像素数据传入 draw()
    // 注意：必须先创建窗口并绑定 GL 上下文，才能加载 GL 函数指针和编译着色器
    Screen(const char *vertexPath, const char *fragmentPath, int width, int height)
    {
        window = glfwCreateWindow(width, height, "RTWC Preview", NULL, NULL);

        glfwMakeContextCurrent(window);
        gladLoadGL(); // 上下文就绪后再加载 GL 函数指针
        openglShader = new Shader(vertexPath, fragmentPath);

        float verts[] = {
            -1.f,
            -1.f,
            1.f,
            -1.f,
            -1.f,
            1.f,
            1.f,
            -1.f,
            1.f,
            1.f,
            -1.f,
            1.f,
        };
        glGenVertexArrays(1, &s_vao);
        glGenBuffers(1, &s_vbo);
        glBindVertexArray(s_vao);
        glBindBuffer(GL_ARRAY_BUFFER, s_vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void *)0);
        glEnableVertexAttribArray(0);
        glBindVertexArray(0);

        // 显示纹理（RGBA8）
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, NULL);

        // 注册 CUDA 图形资源：&cudaTex 是 cudaGraphicsResource**
        cudaGraphicsGLRegisterImage(&cudaTex, tex, GL_TEXTURE_2D,
                                    cudaGraphicsRegisterFlagsWriteDiscard);
    }

    void draw(const uchar4 *d_rgba, int width, int height)
    {
        cudaGraphicsMapResources(1, &cudaTex, 0);
        cudaArray_t d_arr;
        cudaGraphicsSubResourceGetMappedArray(&d_arr, cudaTex, 0, 0);
        cudaMemcpy2DToArray(d_arr, 0, 0, d_rgba,
                            width * sizeof(uchar4),
                            width * sizeof(uchar4), height,
                            cudaMemcpyDeviceToDevice);
        cudaGraphicsUnmapResources(1, &cudaTex, 0);

        glClear(GL_COLOR_BUFFER_BIT);
        openglShader->use();
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex);
        glUniform1i(glGetUniformLocation(openglShader->ID, "uTex"), 0);
        glBindVertexArray(s_vao);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glBindVertexArray(0);

        glfwSwapBuffers(window);
    }

    bool close()
    {
        return glfwWindowShouldClose(window);
    }

    Camera_Movement processKeyBoard()
    {

        if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
            glfwSetWindowShouldClose(window, true);

        if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
            return FORRWORD;
        if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
            return BACKWARD;
        if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
            return LEFT;
        if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
            return RIGHT;
        if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS)
            return UP;
        if (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS)
            return DOWN;
        if (glfwGetKey(window, GLFW_KEY_F12) == GLFW_PRESS)
            return SAVE;

        return NONE; // 没有按键时也要有返回值
    }

    // 仿 processKeyBoard 的轮询封装：右键按住返回 true，并通过 dx/dy 输出本帧鼠标位移
    // （窗口坐标，向右/向下为正；按下瞬间自动取基准点，避免视角跳变）
    bool processMouse(double &dx, double &dy)
    {
        if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) != GLFW_PRESS)
        {
            firstMouse = true; // 松开后重置，下次按下重新取基准
            return false;
        }

        double mx, my;
        glfwGetCursorPos(window, &mx, &my);

        if (firstMouse)
        {
            lastMouseX = mx;
            lastMouseY = my;
            firstMouse = false;
        }

        dx = mx - lastMouseX;
        dy = my - lastMouseY;
        lastMouseX = mx;
        lastMouseY = my;
        return true;
    }

    ~Screen()
    {
        cudaGraphicsUnregisterResource(cudaTex);
        glDeleteTextures(1, &tex);
        glDeleteVertexArrays(1, &s_vao);
        glDeleteBuffers(1, &s_vbo);
        delete openglShader;
        glfwDestroyWindow(window);
    }
};

#endif