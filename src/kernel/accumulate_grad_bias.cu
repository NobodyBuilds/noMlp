#include "kernels.cuh"

template <typename fp>
__global__ void accumulate_grad_bias(
    int n, int d, int lb, const void *dDelta, int nodedatasize, int curbatch, void *bias_grad)
{
    const fp *dDelta_ptr = static_cast<const fp *>(dDelta);
    fp* bias_grad_ptr = static_cast<fp *>(bias_grad);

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
        {
            biasgrad += smem[k * blockDim.x + threadIdx.x];
        }

        bias_grad_ptr[lb + i] = static_cast<fp>(static_cast<Compute>(bias_grad_ptr[lb + i]) + biasgrad);
    }
}

template __global__ void accumulate_grad_bias<float>(
    int, int, int, const void *, int, int, void *);
template __global__ void accumulate_grad_bias<double>(
    int, int, int, const void *, int, int, void *);
template __global__ void accumulate_grad_bias<__half>(
    int, int, int, const void *, int, int, void *);
template __global__ void accumulate_grad_bias<__nv_bfloat16>(
    int, int, int, const void *, int, int, void *);
