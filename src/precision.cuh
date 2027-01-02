#pragma once

#include "kernel/kernels.cuh"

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
