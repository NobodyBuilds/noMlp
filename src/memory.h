#pragma once
#include "noMlp.h"
#include <vector>
#include "globals.h"
#include <cuda_runtime.h>
#include "backpropkernels.cuh"






inline bool allocatemlpmemory(noMlp &m)
{
    modelconfig &model = m.modeldata;

    if (!getmem(m.d_weights, m.weightbuffersize * sizeof(float), "device weights")) return false;
    if (!getmem(m.column_major_weights, m.weightbuffersize * sizeof(float), "device column-major weights")) return false;
    if (!getmem(m.d_bias, m.biasbuffersize * sizeof(float), "device bias")) return false;
    if (!getmem(m.d_nodevals, static_cast<size_t>(model.batchsize) * m.nodedatabuffersize * sizeof(float), "device node values")) return false;
    if (!getmem(m.d_preact, static_cast<size_t>(model.batchsize) * m.nodedatabuffersize * sizeof(float), "device preactivations")) return false;
    if (!getmem(m.d_delta, static_cast<size_t>(model.batchsize) * m.nodedatabuffersize * sizeof(float), "device deltas")) return false;

    if(!getmem(m.d_outputs, static_cast<size_t>(model.batchsize) * model.node_out * sizeof(float), "device outputs")) return false;

    const size_t input_capacity = static_cast<size_t>(model.batchsize) * model.node_in;
    const size_t target_capacity = static_cast<size_t>(model.batchsize) * model.node_out;
        
    if (!getmem(m.d_inputs, input_capacity * sizeof(float), "device inputs")) return false;
    if (!getmem(m.d_target, target_capacity * sizeof(float), "device targets")) return false;
    if (!getmem(m.d_inputs_grad, input_capacity * sizeof(float), "device input gradients")) return false;

    if (!getmem(m.weights_grad, m.weightbuffersize * sizeof(float), "device weights gradients")) return false;
    if (!getmem(m.bias_grad, m.biasbuffersize * sizeof(float), "device bias gradients")) return false;


    if (!memset(m.weights_grad, 0, m.weightbuffersize * sizeof(float), "device weights gradients")) return false;
    if (!memset(m.bias_grad, 0, m.biasbuffersize * sizeof(float), "device bias gradients")) return false;

    if (!memCopy(m.d_weights, m.host_weights_array.data(), m.weightbuffersize * sizeof(float), cudaMemcpyHostToDevice, "weights to device")) return false;
    if (!memCopy(m.d_bias, m.host_bias_array.data(), m.biasbuffersize * sizeof(float), cudaMemcpyHostToDevice, "bias to device")) return false;

    convert_weights_to_column_major(m);




    return true;
}
