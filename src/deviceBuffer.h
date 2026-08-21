#ifndef DEVICE_BUFFER_H
#define DEVICE_BUFFER_H

#include <cuda_runtime.h>
#include <cstddef>
#include <vector>

// 设备内存的 RAII 封装：构造分配、析构自动释放，禁止拷贝（避免双重释放）
// 用法：deviceBuffer<vec3> buf(n);      分配 n 个元素
//      deviceBuffer<vec3> buf; buf.upload(hostVec);  从 vector 上传
//      buf.get() 取裸指针给 kernel / struct 聚合初始化
//      buf.zero() 清零
template <typename T>
class deviceBuffer
{
public:
    deviceBuffer() = default;
    explicit deviceBuffer(size_t count) { alloc(count); }

    // 独占设备内存：禁止拷贝
    deviceBuffer(const deviceBuffer &) = delete;
    deviceBuffer &operator=(const deviceBuffer &) = delete;

    deviceBuffer(deviceBuffer &&other) noexcept
        : ptr_(other.ptr_), count_(other.count_)
    {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }
    deviceBuffer &operator=(deviceBuffer &&other) noexcept
    {
        if (this != &other)
        {
            free();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    ~deviceBuffer() { free(); }

    void alloc(size_t count)
    {
        free();
        count_ = count;
        if (count_)
            cudaMalloc(&ptr_, count_ * sizeof(T));
    }

    template <typename U>
    void upload(const std::vector<U> &host)
    {
        alloc(host.size());
        if (count_)
            cudaMemcpy(ptr_, host.data(), count_ * sizeof(T), cudaMemcpyHostToDevice);
    }

    void zero()
    {
        if (count_)
            cudaMemset(ptr_, 0, count_ * sizeof(T));
    }

    T *get() { return ptr_; }
    const T *get() const { return ptr_; }
    size_t size() const { return count_; }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    void free()
    {
        if (ptr_)
        {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    T *ptr_ = nullptr;
    size_t count_ = 0;
};

#endif
