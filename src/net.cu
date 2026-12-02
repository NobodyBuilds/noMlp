#include "noMlp.h"
#include "globals.h"
#include "activations.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <iostream>
#include <random>
#include <algorithm>
#include <cmath>
#include "softmax.cuh"
#include "train_batch.cuh"

std::vector<float> noMlp::forward(const std::vector<float> &inputs, int batchsize)
{

    noMlp &m = *this;
    inusebatchsize = 0;
    int curbatch = batchsize == -1 ? modeldata.batchsize : batchsize;
    if (curbatch > modeldata.batchsize)
    {
        printf("the batchsize is larger than the model initilized batchsize , the bactchsize should be less than or equal to the model batchsize \n");
        return {};
    }

    if (inputs.size() != m.modeldata.node_in * curbatch)
    {
        printf("the inputs size does not match to batchsize * inputs \n");
        return {};
    }
    if (!geterror(" inputs memcpy ", cudaMemcpy(m.d_inputs, inputs.data(), inputs.size() * sizeof(float), cudaMemcpyHostToDevice)))
    {
        return {};
    }

    for (int l = 0; l < m.layers.size(); l++)
    {
        int n = m.layers[l].node_out;
        int threads = n > 1024 ? 1024 : n > 512 ? 512
                                                : 256;
        threads = m.layers[l].node_out > 512 ? 512 : m.layers[l].node_out;
        int blocks = (m.layers[l].node_out + threads - 1) / threads;
        int shared_bytes = m.layers[l].node_in * sizeof(float);

        int nin = l == 0 ? m.layers[l].node_in : m.layers[l - 1].node_out;
        int wl = m.layers[l].weight_index;
        int d = m.layers[l].nodedata_index;
        int b = m.layers[l].bias_index;
        int p = l == 0 ? 0 : m.layers[l - 1].nodedata_index;

        bool isout = (l == m.layers.size() - 1);
        dim3 grid2(blocks, curbatch);
        solvelayersbatch<<<grid2, threads>>>(m.layers[l].node_out, nin, wl, d, b, p, isout, m.d_weights, m.d_bias, m.d_preact, m.d_nodevals, m.nodedatabuffersize, m.activationInt, m.d_inputs, l == 0);
    }

    if(modeldata.output_mode==outputmode::softmaxCrossEntrophy)
    {
      applySoftmax(*this,curbatch);
    }


    host_outputs.resize(
        static_cast<size_t>(curbatch) * modeldata.node_out);
    int d = m.layers.back().nodedata_index;
    if (!geterror("mem cpy back to host", cudaMemcpy2D(m.host_outputs.data(),
                                                       m.modeldata.node_out * sizeof(float),
                                                       m.d_nodevals + d,
                                                       static_cast<size_t>(nodedatabuffersize) * sizeof(float),
                                                       m.modeldata.node_out * sizeof(float),
                                                       curbatch,
                                                       cudaMemcpyDeviceToHost)))
    {
        return {};
    }

    m.inusebatchsize = curbatch;

    return m.host_outputs;
}
