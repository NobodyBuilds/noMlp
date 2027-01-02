#pragma once

#include <cuda_runtime.h>
#include "activations.h"
#include "precision.h"

template <typename fp>
static __global__ void compute_delta(int n, int d, int l1_nout, int l1w, int l1_nin,
                              int l1d, bool outlayer, const void *__restrict__ nodedata, void *dDelta,
                              const void *__restrict__ dWeights, const void *__restrict__ dtarget,
                              const void *__restrict__ dpreact, int nodedatasize, int activation_type,
                              bool external_grad, bool softmax, int curbatch)
{

    const fp* nodedata_ptr = static_cast<const fp*>(nodedata);
    const fp* dWeights_ptr = static_cast<const fp*>(dWeights);
    fp* dDelta_ptr = static_cast<fp*>(dDelta);
    const fp* dtarget_ptr = static_cast<const fp*>(dtarget);
    const fp* dpreact_ptr = static_cast<const fp*>(dpreact);

    using Compute = ComputeType<fp>;
    extern __shared__ __align__(alignof(double)) unsigned char shared[];
    fp *s_input = reinterpret_cast<fp *>(shared);

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    int tm = blockDim.y;
    int tn = blockDim.x;
    constexpr int tk = 64;
    fp *s_weight = s_input + tm * tk;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    if (!outlayer)
    {

        Compute value = 0;
        for (int start = 0; start < l1_nout; start += tk)
        {

            int idx = start  + tx;
            if (idx < l1_nout && j < curbatch)
            {
                s_input[ty * tk + tx] = dDelta_ptr[j * nodedatasize + l1d +idx];
            }
            else
            {
                s_input[ty * tk + tx] = 0.0f;
            }

            for (int r = ty; r < tk; r += tm)
            {
                int widx = start + r;
                if (widx < l1_nout && i < n)
                {
                    s_weight[r * tn + tx] = dWeights_ptr[l1w + widx * l1_nin + i];
                }
                else
                {
                    s_weight[r * tn + tx] = 0.0f;
                }
            }
            __syncthreads();

            for (int k = 0; k < tk; k++)
            {
                value += static_cast<Compute>(s_input[ty * tk + k]) *
                         static_cast<Compute>(s_weight[k * tn + tx]);
            }
            __syncthreads();
        }
        if (i < n && j < curbatch)
        {

            int off = j * nodedatasize + d + i;
            dDelta_ptr[off] = static_cast<fp>(value * dslope(static_cast<Compute>(dpreact_ptr[off]), activation_type));
        }
    }
    else
    {
        if (i >= n||j>=curbatch)
            return;

        const int outputOffset = j * nodedatasize + d;
        const int targetOffset = j * n;
        if (external_grad && softmax)
        {
            Compute dot = 0;
            for (int k = 0; k < n; k++)
            {
                dot += static_cast<Compute>(nodedata_ptr[outputOffset + k]) *
                       static_cast<Compute>(dtarget_ptr[targetOffset + k]);

            }
            const auto p = static_cast<Compute>(nodedata_ptr[outputOffset + i]);
            const auto g = static_cast<Compute>(dtarget_ptr[targetOffset + i]);
            dDelta_ptr[outputOffset + i] = static_cast<fp>(p * (g - dot));
        }
        else if (external_grad)
        {
            dDelta_ptr[outputOffset + i] = dtarget_ptr[targetOffset + i];
        }
        else
        {
            dDelta_ptr[outputOffset + i] =
                static_cast<fp>(static_cast<Compute>(nodedata_ptr[outputOffset + i]) -
                                static_cast<Compute>(dtarget_ptr[targetOffset + i]));
        }
    }
}

template <typename fp>
static __global__ void accumulate_grad_bias(
    int n, int d, int lb, const void *dDelta,
    int nodedatasize, int curbatch, void *bias_grad)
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

template <typename fp>
static __global__ void acumulate_grad_weights(
    int n, int nin, int l, int lw, int d, int l1d,
    const void *dDelta, const void *ddata,
    const void *dNodeData, int nodedatasize, int curbatch, void *weights_grad)
{

    const fp *dDelta_ptr = static_cast<const fp *>(dDelta);
    const fp *ddata_ptr = static_cast<const fp *>(ddata);
    const fp *dNodeData_ptr = static_cast<const fp *>(dNodeData);
    fp* weights_grad_ptr = static_cast<fp *>(weights_grad);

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
    weights_grad_ptr[weightIndex] = static_cast<fp>(static_cast<Compute>(weights_grad_ptr[weightIndex]) + wgrad);
}

template <typename fp>
bool launchcompute_delta(noMlp &m, int curbatch, const void *targets, bool external_gradient)
{
    const bool softmax = m.modeldata.output_mode == outputmode::softmaxCrossEntrophy;
    for (int l = m.layers_count - 1; l >= 0; --l)
    {
        const auto &layer = m.layers[l];
        const bool outlayer = l == m.layers_count - 1;
        const auto &next = m.layers[outlayer ? l : l + 1];
        const dim3 block(64, 8);
        constexpr int tk = 64;
        const dim3 grid((layer.node_out + block.x - 1) / block.x,
                        (curbatch + block.y - 1) / block.y);
        const auto smem_bytes = (block.y * tk + tk * block.x) * sizeof(fp);
        compute_delta<fp><<<grid, block, smem_bytes>>>(
            layer.node_out, layer.nodedata_index, next.node_out, next.weight_index, next.node_in,
            next.nodedata_index, outlayer, m.d_nodevals, m.d_delta, m.column_major_weights, targets,
            m.d_preact, m.nodedatabuffersize, m.activationInt, external_gradient, softmax, curbatch);
        if (!geterror("launch batch delta kernel", cudaGetLastError()))
            return false;
    }
    return true;
}
