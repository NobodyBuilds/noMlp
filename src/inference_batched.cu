#include <cuda.h>
#include "noMlp.h"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include "softmax.cuh"
#include "precision.h"
#include "kernel/kernels.cuh"

template <typename fp>
bool runnetinf(int curBatch, noMlp &m)
{
	for (int l = 0; l < m.layers.size(); l++)
    {
        int n = m.layers[l].node_out;

        int nin = l == 0 ? m.layers[l].node_in : m.layers[l - 1].node_out;
        int wl = m.layers[l].weight_index;
        int d = m.layers[l].nodedata_index;
        int b = m.layers[l].bias_index;
        int p = l == 0 ? 0 : m.layers[l - 1].nodedata_index;

        bool isout = (l == m.layers.size() - 1);
        dim3 block(32, 16);

        int TM = block.y;
        int TN = block.x;
        int TK = 64;

        dim3 grid(
            (n + TN - 1) / TN,
            (curBatch + TM - 1) / TM);

        size_t smem_bytes =
            (TM * TK + TK * TN) * sizeof(fp);
        solvelayersbatchinf<fp><<<grid, block, smem_bytes>>>(m.layers[l].node_out, nin, wl, d, b, p, isout, m.d_weights, m.d_bias, m.d_nodevals, m.nodedatabuffersize, m.activationInt, m.d_inputs, l == 0, curBatch);
        if (!geterror("launch inference layer", cudaGetLastError()))
            return false;
    }

    if (m.modeldata.output_mode == outputmode::softmaxCrossEntrophy)
        return applySoftmax<fp>(m, curBatch);
    return true;
}

std::vector<float> noMlp::inference_batch(std::vector<float> &inputs)
{
    active_input_ptr = nullptr;
    inusebatchsize = 0;
    if (layers.empty() || modeldata.batchsize <= 0 || inputs.empty() ||
        inputs.size() % modeldata.node_in != 0)
    {
        printf("nomlp: inference_batch needs an initialized model and complete input samples\n");
        return {};
    }

    const std::size_t samples = inputs.size() / modeldata.node_in;
    const std::size_t width = modeldata.node_out;
    const std::size_t capacity = modeldata.batchsize;
    host_outputs.resize(samples * width);

    const bool success = dispatch_precision(precision(), [&]<typename fp> {
        for (std::size_t start = 0; start < samples; start += capacity)
        {
            const int curbatch = static_cast<int>(std::min(capacity, samples - start));
            if (!copy_from_host<fp>(d_inputs, inputs.data() + start * modeldata.node_in,
                                    static_cast<std::size_t>(curbatch) * modeldata.node_in, "copy inference inputs") ||
                !runnetinf<fp>(curbatch, *this) ||
                !copy_to_host<fp>(host_outputs.data() + start * width, d_nodevals, width, curbatch,
                                  nodedatabuffersize, layers.back().nodedata_index, "copy inference outputs"))
                return false;
        }
        return true;
    });
    if (!success)
        return {};
    return host_outputs;
}
