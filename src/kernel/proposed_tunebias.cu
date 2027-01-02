#include "kernels.cuh"
#include "../adam.h"

template <typename fp, typename fp2, typename fp4>
__global__ void proposed_tunebias(
    int n, int d, int lb, const void *dDelta, void *dBias, int nodedatasize, int curbatch,
    void *adam_bias, fp4 beta, ComputeType<fp> d_lr)
{
    const fp *dDelta_ptr = static_cast<const fp *>(dDelta);
    fp *dBias_ptr = static_cast<fp *>(dBias);
    fp2* adam_bias_ptr = static_cast<fp2 *>(adam_bias);

    using Compute = ComputeType<fp>;
    extern __shared__ __align__(alignof(double)) unsigned char shared[];
    Compute *smem = reinterpret_cast<Compute *>(shared);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = threadIdx.y;

    Compute sum = 0;
    if (i < n)
    {
        for (int b = y; b < curbatch; b += blockDim.y)
            sum += static_cast<Compute>(dDelta_ptr[b * nodedatasize + d + i]);
        smem[y * blockDim.x + threadIdx.x] = sum;
    }

    __syncthreads();

    if (y == 0 && i < n)
    {
        Compute biasgrad = 0;
#pragma unroll 8
        for (int k = 0; k < blockDim.y; ++k)
            biasgrad += smem[k * blockDim.x + threadIdx.x];

        adam_update(dBias_ptr[lb + i], adam_bias_ptr[lb + i], biasgrad / static_cast<Compute>(curbatch),
                    d_lr, beta);
    }
}

template __global__ void proposed_tunebias<float, float2, float4>(
    int, int, int, const void *, void *, int, int, void *, float4, ComputeType<float>);
template __global__ void proposed_tunebias<double, double2, double4>(
    int, int, int, const void *, void *, int, int, void *, double4, ComputeType<double>);
template __global__ void proposed_tunebias<__half, float2, float4>(
    int, int, int, const void *, void *, int, int, void *, float4, ComputeType<__half>);
template __global__ void proposed_tunebias<__nv_bfloat16, float2, float4>(
    int, int, int, const void *, void *, int, int, void *, float4, ComputeType<__nv_bfloat16>);
