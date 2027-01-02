#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math_constants.h>
#include <cmath>
#include <type_traits>
#include "softmax.cuh"
#include "precision.h"

template <typename d_f>
__global__ void d_softmax(int n, int didx, int nds, void *data)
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

template <typename d_f>
bool applySoftmax(noMlp &m, int curbatch)
{
    const int n = m.modeldata.node_out;
    const int threads = n>1024 ?1024: n>512 ? 512 : 256;
    const size_t smem = static_cast<size_t>(threads) * sizeof(ComputeType<d_f>);
    d_softmax<d_f><<<curbatch, threads, smem>>>(
        n,
        m.layers[m.layers_count - 1].nodedata_index,
        m.nodedatabuffersize,
        m.d_nodevals);
    return geterror("launch softmax", cudaGetLastError());
}
template bool applySoftmax<float>(noMlp &, int);
template bool applySoftmax<double>(noMlp &, int);
template bool applySoftmax<__half>(noMlp &, int);
template bool applySoftmax<__nv_bfloat16>(noMlp &, int);
