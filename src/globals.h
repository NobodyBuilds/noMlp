#pragma once
#include <cuda_runtime.h>
#include <string>
#include <cstdio>

// Shared CUDA launch helpers.
inline int blocks(int n, int thread)
{
    return (n + thread - 1) / thread;
}

inline bool freemem(float *&ptr, const char *label)
{
    if (ptr != nullptr)
    {
        const cudaError_t err = cudaFree(ptr);
        std::string msg = "Failed to free device memory for ->" + std::string(label);
        const char *newLabel = msg.c_str();
        geterror(newLabel, err);
        if (err == cudaSuccess)
            ptr = nullptr;
        return (err == cudaSuccess);
    }
    return true;
}

inline bool getmem(float *&ptr, size_t size, const char *label)
{
    if (ptr != nullptr)
    {
         std::string msg =  std::string(label) + ": already allocated, freeing before allocating new memory";
        const char *newLabel = msg.c_str();
        if(!freemem(ptr, newLabel))
        {
            return false;
        }
    }
    const cudaError_t err = cudaMalloc(&ptr, size);
    std::string msg = "Failed to allocate device memory for ->" + std::string(label);
    const char *newLabel = msg.c_str();
    geterror(newLabel, err);
    if (err != cudaSuccess)
        ptr = nullptr;
    return err == cudaSuccess;
}

inline bool memset(float *ptr, int value, size_t size, const char *label)
{
    const cudaError_t err = cudaMemset(ptr, value, size);
    std::string msg = "Failed to memset device memory for ->" + std::string(label);
    const char *newLabel = msg.c_str();
    geterror(newLabel, err);
    return err == cudaSuccess;
}

inline bool memCopy(float *dst, const float *src, size_t size, cudaMemcpyKind kind, const char *label)
{
    const cudaError_t err = cudaMemcpy(dst, src, size, kind);
    
    std::string msg = "Failed to copy memory for ->" + std::string(label);
    const char *newLabel = msg.c_str();
    geterror(newLabel, err);
    return err == cudaSuccess;
}