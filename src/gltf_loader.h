#ifndef GLTF_LOADER_H
#define GLTF_LOADER_H

#include "scene.h"

// 加载模型文件（.gltf/.glb/.obj 等，走 Assimp）。
// 把节点层级 + mesh + 材质追加进 Scene，文件根挂在 scene.nodes[0]（世界根）下。
// scale：整体缩放（glTF 单位是「米」；模型太大/太小就传这个值）。
// 返回文件根节点在 scene.nodes 里的下标；失败返回 -1。
int32_t loadModel(const char *path, Scene &scene, float scale = 1.0f);

#endif
