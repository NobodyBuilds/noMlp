#pragma once

#include "precision.h"

template <typename To, typename From>
static __global__ void convert_device_buffer(std::size_t count, std::size_t cols,
                                             std::size_t stride, std::size_t offset,
                                             void *destination, const void *source)
{
    const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count)
    {
        const auto *input = static_cast<const From *>(source);
        auto *output = static_cast<To *>(destination);
        const auto input_index = offset + (index / cols) * stride + index % cols;
        output[index] = static_cast<To>(input[input_index]);
    }
}

template <typename To, typename From>
bool convert_device(void *destination, const void *source, std::size_t cols,
                    std::size_t rows, std::size_t stride, std::size_t offset)
{
    constexpr int threads = 256;
    const auto count = rows * cols;
    convert_device_buffer<To, From><<<(count + threads - 1) / threads, threads>>>(
        count, cols, stride, offset, destination, source);
    return geterror("convert device buffer precision", cudaGetLastError());
}
