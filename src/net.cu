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

    inusebatchsize = 0;
    int curbatch = batchsize == -1 ? modeldata.batchsize : batchsize;
    if (curbatch > modeldata.batchsize)
    {
        printf("the batchsize is larger than the model initilized batchsize , the bactchsize should be less than or equal to the model batchsize \n");
        return {};
    }

    if (inputs.size() != modeldata.node_in * curbatch)
    {
        printf("the inputs size does not match to batchsize * inputs \n");
        return {};
    }
    if (!geterror(" inputs memcpy ", cudaMemcpy(d_inputs, inputs.data(), inputs.size() * sizeof(float), cudaMemcpyHostToDevice)))
    {
        return {};
    }
    active_input_ptr = d_inputs;

    for (int l = 0; l < layers.size(); l++)
    {
        int n = layers[l].node_out;
        int threads = n > 1024 ? 1024 : n > 512 ? 512
                                                : 256;
        threads = layers[l].node_out > 512 ? 512 : layers[l].node_out;
        int blocks = (layers[l].node_out + threads - 1) / threads;
        int shared_bytes = layers[l].node_in * sizeof(float);

        int nin = l == 0 ? layers[l].node_in : layers[l - 1].node_out;
        int wl = layers[l].weight_index;
        int d = layers[l].nodedata_index;
        int b = layers[l].bias_index;
        int p = l == 0 ? 0 : layers[l - 1].nodedata_index;

        bool isout = (l == layers.size() - 1);
        dim3 block(32, 16);

        int TM = block.y;
        int TN = block.x;
        int TK = 64;

        dim3 grid(
            (n + TN - 1) / TN,
            (curbatch + TM - 1) / TM);

        size_t smem_bytes =
            (TM * TK + TK * TN) * sizeof(float);
        solvelayersbatch<<<grid, block, smem_bytes>>>(layers[l].node_out, nin, wl, d, b, p, isout, d_weights, d_bias, d_preact, d_nodevals, nodedatabuffersize, activationInt, d_inputs, l == 0, curbatch);
    }

    if (modeldata.output_mode == outputmode::softmaxCrossEntrophy)
    {
        applySoftmax(*this, curbatch);
    }

    host_outputs.resize(
        static_cast<size_t>(curbatch) * modeldata.node_out);
    int d = layers.back().nodedata_index;
    if (!geterror("mem cpy back to host", cudaMemcpy2D(host_outputs.data(),
                                                       modeldata.node_out * sizeof(float),
                                                       d_nodevals + d,
                                                       static_cast<size_t>(nodedatabuffersize) * sizeof(float),
                                                       modeldata.node_out * sizeof(float),
                                                       curbatch,
                                                       cudaMemcpyDeviceToHost)))
    {
        return {};
    }

    inusebatchsize = curbatch;

    return host_outputs;
}

float *noMlp::forward_device(float *inputs, int batchsize)
{
    inusebatchsize = 0;
    int curbatch = batchsize == -1 ? modeldata.batchsize : batchsize;
    if (curbatch > modeldata.batchsize)
    {
        printf("the batchsize is larger than the model initilized batchsize , the bactchsize should be less than or equal to the model batchsize \n");
        return nullptr;
    }
    if (inputs == nullptr ||
        curbatch <= 0 ||
        curbatch > modeldata.batchsize ||
        layers.empty() ||
        d_outputs == nullptr)
    {
        return nullptr;
    }

    for (int l = 0; l < layers.size(); l++)
    {
        int n = layers[l].node_out;

        int nin = l == 0 ? layers[l].node_in : layers[l - 1].node_out;
        int wl = layers[l].weight_index;
        int d = layers[l].nodedata_index;
        int b = layers[l].bias_index;
        int p = l == 0 ? 0 : layers[l - 1].nodedata_index;

        bool isout = (l == layers.size() - 1);
        dim3 block(32, 16);

        int TM = block.y;
        int TN = block.x;
        int TK = 64;

        dim3 grid(
            (n + TN - 1) / TN,
            (curbatch + TM - 1) / TM);

        size_t smem_bytes =
            (TM * TK + TK * TN) * sizeof(float);
        solvelayersbatch<<<grid, block, smem_bytes>>>(layers[l].node_out, nin, wl, d, b, p, isout, d_weights, d_bias, d_preact, d_nodevals, nodedatabuffersize, activationInt, inputs, l == 0, curbatch);
    }

    if (modeldata.output_mode == outputmode::softmaxCrossEntrophy)
    {
        applySoftmax(*this, curbatch);
    }

    if (nodedatabuffersize == modeldata.node_out) // no batch padding, we can return hte pointer
    {
        active_input_ptr = inputs;
        inusebatchsize = curbatch;
        return d_nodevals + layers.back().nodedata_index;
    }

    if (!geterror("mem cpy outputs to device", cudaMemcpy2DAsync(
                                                   d_outputs,
                                                   modeldata.node_out * sizeof(float),
                                                   d_nodevals + layers.back().nodedata_index,
                                                   nodedatabuffersize * sizeof(float),
                                                   modeldata.node_out * sizeof(float),
                                                   curbatch,
                                                   cudaMemcpyDeviceToDevice)))
    {
        return nullptr;
    }
    active_input_ptr = inputs;
inusebatchsize = curbatch;

    return d_outputs;
}