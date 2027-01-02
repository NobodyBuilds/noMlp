#pragma once

#include <cuda_runtime.h>
#include "kernel/kernels.cuh"
#include "softmax.cuh"

template <typename fp>
bool launch_forward(noMlp &m, int curbatch, const void *inputs)
{
    for (int l = 0; l < m.layers_count; ++l)
    {
        const auto &layer = m.layers[l];
        const int previous = l == 0 ? 0 : m.layers[l - 1].nodedata_index;
        const bool isout = l == m.layers_count - 1;
        const dim3 block(32, 16);
        constexpr int tk = 64;
        const dim3 grid((layer.node_out + block.x - 1) / block.x,
                        (curbatch + block.y - 1) / block.y);
        const std::size_t smem_bytes = (block.y * tk + tk * block.x) * sizeof(fp);
        solvelayersbatch<fp><<<grid, block, smem_bytes>>>(
            layer.node_out, layer.node_in, layer.weight_index, layer.nodedata_index,
            layer.bias_index, previous, isout, m.d_weights, m.d_bias, m.d_preact,
            m.d_nodevals, m.nodedatabuffersize, m.activationInt, inputs, l == 0, curbatch);
        if (!geterror("launch batch layer", cudaGetLastError()))
            return false;
    }

    if (m.modeldata.output_mode == outputmode::softmaxCrossEntrophy)
        return applySoftmax<fp>(m, curbatch);
    return true;
}
