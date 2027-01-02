#pragma once
#include <cuda_runtime.h>
#include <string>
#include <cstdio>

#include "precision.h"

// Shared CUDA launch helpers.
inline int blocks(int n, int thread)
{
    return (n + thread - 1) / thread;
}

template<typename x> 
inline bool freemem(x *&ptr, const char *label)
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

template<typename x> 
inline bool getmem(x *&ptr, size_t size, const char *label)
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

template<typename x> 
inline bool memset(x *ptr, int value, size_t size, const char *label)
{
    const cudaError_t err = cudaMemset(ptr, value, size);
    std::string msg = "Failed to memset device memory for ->" + std::string(label);
    const char *newLabel = msg.c_str();
    geterror(newLabel, err);
    return err == cudaSuccess;
}

inline bool memCopy(void *dst, const void *src, size_t size, cudaMemcpyKind kind, const char *label)
{
    const cudaError_t err = cudaMemcpy(dst, src, size, kind);
    
    std::string msg = "Failed to copy memory for ->" + std::string(label);
    const char *newLabel = msg.c_str();
    geterror(newLabel, err);
    return err == cudaSuccess;
}

bool convert_weights_to_column_major(noMlp &m);