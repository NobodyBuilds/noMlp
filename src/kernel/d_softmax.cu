#include "kernels.cuh"
#include <cmath>
#include <math_constants.h>

template <typename d_f>
__global__ void d_softmax(
    int n, int didx, int nds, void *data)
{
    using Compute = ComputeType<d_f>;
    d_f *values = static_cast<d_f *>(data);
    extern __shared__ __align__(alignof(double)) unsigned char shared[];
    Compute *reduction = reinterpret_cast<Compute *>(shared);

    const int sample = blockIdx.x;
    const int tid = threadIdx.x;
    const int sample_offset = sample * nds + didx;


    Compute local_max = -CUDART_INF_F;
    for (int i = tid; i < n; i += blockDim.x)
        local_max = std::fmax(local_max, static_cast<Compute>(values[sample_offset + i]));

    reduction[tid] = local_max;
    __syncthreads();


    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            reduction[tid] = std::fmax(reduction[tid], reduction[tid + stride]);
        __syncthreads();
    }
    const Compute max_value = reduction[0];
    __syncthreads();


    Compute local_sum = 0;
    for (int i = tid; i < n; i += blockDim.x)
        local_sum += std::exp(static_cast<Compute>(values[sample_offset + i]) - max_value);

    reduction[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            reduction[tid] += reduction[tid + stride];
        __syncthreads();
    }
    const Compute denominator = reduction[0];


    for (int i = tid; i < n; i += blockDim.x)
    {
        const int index = sample_offset + i;
        values[index] = static_cast<d_f>(std::exp(static_cast<Compute>(values[index]) - max_value) / denominator);
    }
}

template __global__ void d_softmax<float>(
    int, int, int, void *);
template __global__ void d_softmax<double>(
    int, int, int, void *);
template __global__ void d_softmax<__half>(
    int, int, int, void *);
template __global__ void d_softmax<__nv_bfloat16>(
    int, int, int, void *);
