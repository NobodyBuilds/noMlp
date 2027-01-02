#include <iostream>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include "noMlp.h"
#include "globals.h"
#include "activations.h"
#include "adam.h"
#include "backpropbatched.h"
#include "backpropkernels.cuh"

#include <cmath>


template <typename fp, typename fp2, typename fp4>
__global__ void proposed_tunebias(
    int n, int d, int lb, const void *dDelta, void *dBias,
    int nodedatasize, int curbatch, void *adam_bias, fp4 beta, ComputeType<fp> d_lr)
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


template <typename fp, typename fp2, typename fp4>
__global__ void proposed_tuneweights(
    int n, int nin, int l, int lw, int d, int l1d,
    const void *dDelta, const void *ddata, void *dWeights,
    const void *dNodeData, int nodedatasize, int curbatch,
    void *adam_weights, fp4 beta, ComputeType<fp> d_lr)
{

    const fp *dDelta_ptr = static_cast<const fp *>(dDelta);
    const fp *ddata_ptr = static_cast<const fp *>(ddata);
    fp *dWeights_ptr = static_cast<fp *>(dWeights);
    const fp *dNodeData_ptr = static_cast<const fp *>(dNodeData);
    fp2 *adam_weights_ptr = static_cast<fp2 *>(adam_weights);



    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || k >= nin)
        return;

    using Compute = ComputeType<fp>;
    Compute wgrad = 0;
    for (int b = 0; b < curbatch; ++b)
    {
        const int offset = b * nodedatasize;
        const fp nodeValue = (l == 0)
                                    ? ddata_ptr[b * nin + k]
                                    : dNodeData_ptr[offset + l1d + k];
        wgrad += static_cast<Compute>(dDelta_ptr[offset + d + i]) * static_cast<Compute>(nodeValue);
    }

    const int weightIndex = lw + k * n + i;
    adam_update(dWeights_ptr[weightIndex], adam_weights_ptr[weightIndex],
                wgrad / static_cast<Compute>(curbatch), d_lr, beta);
}

template <typename fp, typename fp2, typename fp4>
bool backpropogationbatch(int cb, noMlp &m)
{

    if (cb <= 0 || m.layers.empty() || m.d_delta == nullptr ||
        m.d_weights == nullptr || m.d_bias == nullptr || m.d_target == nullptr ||
        m.d_inputs == nullptr || m.d_nodevals == nullptr || m.d_preact == nullptr ||
        m.adam_weights == nullptr || m.adam_bias == nullptr)
    {
        printf("nomlp: invalid model state for batch backpropagation\n");
        return false;
    }

    if (!launchcompute_delta<fp>(m, cb, m.d_target, false))
        return false;

    const fp4 beta = adam_coefficients<fp4>(m.adam_step);
    for (int l = m.layers_count - 1; l >= 0; l--)
    {
        const int nin = m.layers[l].node_in;
        const int l1d = l == 0 ? 0 : m.layers[l - 1].nodedata_index;
        const int lw = m.layers[l].weight_index;
        const int d = m.layers[l].nodedata_index;
        const int lb = m.layers[l].bias_index;

        const dim3 biasThreads(32, 16);
        const int biasBlocks = (m.layers[l].node_out + biasThreads.x - 1) / biasThreads.x;
        const std::size_t biasShared =
            static_cast<std::size_t>(biasThreads.x) * biasThreads.y * sizeof(ComputeType<fp>);
        proposed_tunebias<fp, fp2, fp4><<<biasBlocks, biasThreads, biasShared>>>(
            m.layers[l].node_out, d, lb, m.d_delta, m.d_bias,
            m.nodedatabuffersize, cb, m.adam_bias, beta, static_cast<ComputeType<fp>>(m.modeldata.lr));

        if (!geterror("launch batch bias-update kernel", cudaGetLastError()))
            return false;

        const dim3 weightThreads(32, 32);
        const dim3 weightBlocks(
            (m.layers[l].node_out + weightThreads.x - 1) / weightThreads.x,
            (nin + weightThreads.y - 1) / weightThreads.y);
        proposed_tuneweights<fp, fp2, fp4><<<weightBlocks, weightThreads>>>(
            m.layers[l].node_out, nin, l, lw, d, l1d,
            m.d_delta, m.d_inputs, m.d_weights, m.d_nodevals,
            m.nodedatabuffersize, cb, m.adam_weights, beta, static_cast<ComputeType<fp>>(m.modeldata.lr));
        if (!geterror("launch batch weight-update kernel", cudaGetLastError()))
            return false;
    }
    m.adam_step++;
    return convert_weights_to_column_major(m);
}

template bool backpropogationbatch<float, float2, float4>(int, noMlp &);
template bool backpropogationbatch<double, double2, double4>(int, noMlp &);
template bool backpropogationbatch<__half, float2, float4>(int, noMlp &);
template bool backpropogationbatch<__nv_bfloat16, float2, float4>(int, noMlp &);
