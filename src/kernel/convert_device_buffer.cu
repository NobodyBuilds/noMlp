#include "kernels.cuh"

template <typename To, typename From>
__global__ void convert_device_buffer(
    std::size_t count, std::size_t cols, std::size_t stride, std::size_t offset, void *destination,
    const void *source)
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

template __global__ void convert_device_buffer<double, float>(
    std::size_t, std::size_t, std::size_t, std::size_t, void *, const void *);
template __global__ void convert_device_buffer<float, double>(
    std::size_t, std::size_t, std::size_t, std::size_t, void *, const void *);
template __global__ void convert_device_buffer<__half, float>(
    std::size_t, std::size_t, std::size_t, std::size_t, void *, const void *);
template __global__ void convert_device_buffer<float, __half>(
    std::size_t, std::size_t, std::size_t, std::size_t, void *, const void *);
template __global__ void convert_device_buffer<__nv_bfloat16, float>(
    std::size_t, std::size_t, std::size_t, std::size_t, void *, const void *);
template __global__ void convert_device_buffer<float, __nv_bfloat16>(
    std::size_t, std::size_t, std::size_t, std::size_t, void *, const void *);
