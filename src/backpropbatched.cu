#include <iostream>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include "noMlp.h"
#include "globals.h"
#include "adam.h"
#include "backpropbatched.h"
#include "backpropkernels.cuh"
#include "kernel/kernels.cuh"

#include <cmath>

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
