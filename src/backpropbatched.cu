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

// Converts each row-major weight matrix to column-major storage.
__global__ void convertr2c(const float *rw, float *cw, int n, int weight_index, int l_out, int lnin)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    const int input = i % lnin;
    const int output = i / lnin;
    cw[weight_index + i] = rw[weight_index + input * l_out + output];
}

void convert_weights_to_column_major(noMlp &m)
{
    for (int layer = 0; layer < m.layers_count; ++layer)
    {
        const layerstruct &weights = m.layers[layer];
        const int l_out = weights.node_out;
        const int lnin = weights.node_in;
        const int weight_index = weights.weight_index;
        const size_t layer_weight_size = static_cast<size_t>(lnin) * l_out;

        convertr2c<<<(layer_weight_size + 255) / 256, 256>>>(
            m.d_weights, m.column_major_weights, static_cast<int>(layer_weight_size),
            weight_index, l_out, lnin);
    }
}

__global__ void compute_delta(int n, int d, int l1_nout, int l1w, int l1_nin,
                              int l1d, bool outlayer, const float *__restrict__ nodedata, float *dDelta,
                              const float *__restrict__ dWeights, const float *__restrict__ dtarget,
                              const float *__restrict__ dpreact, int nodedatasize, int activation_type,
                              bool external_grad, bool softmax, int curbatch)
{
    extern __shared__ float smem[];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    int tm = blockDim.y;
    int tn = blockDim.x;
    int tk = 32;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    if (!outlayer)
    {
        float *s_input = smem;
        float *s_weight = smem + tm * tk;
        float value = 0.0f;
        for (int start = 0; start < l1_nout; start += tk)
        {

            int idx = start  + tx;
            if (idx < l1_nout && j < curbatch)
            {
                s_input[ty * tk + tx] = dDelta[j * nodedatasize + l1d +idx];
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
                    s_weight[r * tn + tx] = dWeights[l1w + widx * l1_nin + i];
                }
                else
                {
                    s_weight[r * tn + tx] = 0.0f;
                }
            }
            __syncthreads();

            for (int k = 0; k < tk; k++)
            {
                value += s_input[ty * tk + k] * s_weight[k * tn + tx];
            }
            __syncthreads();
        }
        if (i < n && j < curbatch)
        {

            int off = j * nodedatasize + d + i;
            dDelta[off] = value * dslope(dpreact[j * nodedatasize + d + i], activation_type);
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
            float dot = 0.0f;
            for (int k = 0; k < n; k++)
            {
                dot += nodedata[outputOffset + k] * dtarget[targetOffset + k];

            }
                float p = nodedata[outputOffset + i];
                float g = dtarget[targetOffset + i];
                dDelta[outputOffset + i] = p * (g - dot);
        }
        else if (external_grad)
        {
            dDelta[outputOffset + i] = dtarget[targetOffset + i];
        }
        else
        {
            dDelta[outputOffset + i] =
                nodedata[outputOffset + i] - dtarget[targetOffset + i];
        }
    }
}
__global__ void proposed_tunebias(
    int n, int d, int lb, const float *dDelta, float *dBias,
    int nodedatasize, int curbatch, float2 *adam_bias, float4 beta, float d_lr)
{
    extern __shared__ float smem[];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = threadIdx.y;

    float sum = 0.0f;
    if (i < n)
    {
        for (int b = y; b < curbatch; b += blockDim.y)
            sum += dDelta[b * nodedatasize + d + i];
        smem[y * blockDim.x + threadIdx.x] = sum;
    }

    __syncthreads();

    if (y == 0 && i < n)
    {
        float biasgrad = 0.0f;
#pragma unroll 8
        for (int k = 0; k < blockDim.y; ++k)
            biasgrad += smem[k * blockDim.x + threadIdx.x];

        adam_update(dBias[lb + i], adam_bias[lb + i], biasgrad / curbatch,
                    d_lr, beta);
    }
}

__global__ void proposed_tuneweights(
    int n, int nin, int l, int lw, int d, int l1d,
    const float *dDelta, const float *ddata, float *dWeights,
    const float *dNodeData, int nodedatasize, int curbatch,
    float2 *adam_weights, float4 beta, float d_lr)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || k >= nin)
        return;

    float wgrad = 0.0f;
    for (int b = 0; b < curbatch; ++b)
    {
        const int offset = b * nodedatasize;
        const float nodeValue = (l == 0)
                                    ? ddata[b * nin + k]
                                    : dNodeData[offset + l1d + k];
        wgrad += dDelta[offset + d + i] * nodeValue;
    }

    const int weightIndex = lw + k * n + i;
    adam_update(dWeights[weightIndex], adam_weights[weightIndex],
                wgrad / curbatch, d_lr, beta);
}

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

    int threads = 256;
    for (int l = m.layers_count - 1; l >= 0; l--)
    {

        int d = m.layers[l].nodedata_index;
        int n = m.layers[l].node_out;
        int l1out = 0, l1w = 0, l1d = 0, l1nin = 0;

        if (l < m.layers_count - 1)
        {
            l1out = m.layers[l + 1].node_out;
            l1w = m.layers[l + 1].weight_index;
            l1d = m.layers[l + 1].nodedata_index;
            l1nin = m.layers[l + 1].node_in;
        }

        bool outlayer = (l == m.layers_count - 1) ? 1 : 0;


        bool softmax = m.modeldata.output_mode == outputmode::softmaxCrossEntrophy;

         dim3 block(32,8);
        int tm =block.y;
        int tn=block.x;
        int tk =32;

        dim3 grid(
            (n + tn - 1) / tn,
            (cb + tm- 1) / tm);

            size_t smem_bytes =(tm*tk+tk*tn)*sizeof(float);
		compute_delta<<<grid, block,smem_bytes>>>(n, d, l1out, l1w, l1nin, l1d, outlayer, m.d_nodevals, m.d_delta, m.column_major_weights, m.d_target, m.d_preact, m.nodedatabuffersize, m.activationInt, false, softmax,cb);
        if (!checkkernel("launch batch delta kernel"))
            return false;
    }

    float betat2 = 1.0f / (1.0f - powf(beta2, m.adam_step));
    float betat1 = 1.0f / (1.0f - powf(beta1, m.adam_step));
    const float4 beta = {beta1, beta2, betat1, betat2};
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
            static_cast<std::size_t>(biasThreads.x) * biasThreads.y * sizeof(float);
        proposed_tunebias<<<biasBlocks, biasThreads, biasShared>>>(
            m.layers[l].node_out, d, lb, m.d_delta, m.d_bias,
            m.nodedatabuffersize, cb, m.adam_bias, beta, m.modeldata.lr);

        const dim3 weightThreads(32, 32);
        const dim3 weightBlocks(
            (m.layers[l].node_out + weightThreads.x - 1) / weightThreads.x,
            (nin + weightThreads.y - 1) / weightThreads.y);
        proposed_tuneweights<<<weightBlocks, weightThreads>>>(
            m.layers[l].node_out, nin, l, lw, d, l1d,
            m.d_delta, m.d_inputs, m.d_weights, m.d_nodevals,
            m.nodedatabuffersize, cb, m.adam_weights, beta, m.modeldata.lr);
        if (!checkkernel("launch batch weight-update kernel"))
            return false;
    }
    m.adam_step++;
    convert_weights_to_column_major(m);
    return true;
}

__global__ void accumulate_grad_bias(
    int n, int d, int lb, const float *dDelta, float *dBias,
    int nodedatasize, int curbatch, float *bias_grad)
{
    extern __shared__ float smem[];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = threadIdx.y;

    float sum = 0.0f;
    if (i < n)
    {
        for (int b = y; b < curbatch; b += blockDim.y)
            sum += dDelta[b * nodedatasize + d + i];
        smem[y * blockDim.x + threadIdx.x] = sum;
    }

    __syncthreads();

    if (y == 0 && i < n)
    {
        float biasgrad = 0.0f;
#pragma unroll 8
        for (int k = 0; k < blockDim.y; ++k)
        {
            biasgrad += smem[k * blockDim.x + threadIdx.x];
        }

        bias_grad[lb + i] += biasgrad;
    }
}

__global__ void acumulate_grad_weights(
    int n, int nin, int l, int lw, int d, int l1d,
    const float *dDelta, const float *ddata, float *dWeights,
    const float *dNodeData, int nodedatasize, int curbatch, float *weights_grad)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || k >= nin)
        return;

    float wgrad = 0.0f;
    for (int b = 0; b < curbatch; ++b)
    {
        const int offset = b * nodedatasize;
        const float nodeValue = (l == 0)
                                    ? ddata[b * nin + k]
                                    : dNodeData[offset + l1d + k];
        wgrad += dDelta[offset + d + i] * nodeValue;
    }

    const int weightIndex = lw + k * n + i;
    weights_grad[weightIndex] += wgrad;
}
