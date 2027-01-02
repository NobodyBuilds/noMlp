#pragma once

#include "kernel/kernels.cuh"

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
