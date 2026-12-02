#pragma once
#include "noMlp.h"
#include <vector>
#include "globals.h"
#include <cuda_runtime.h>






inline bool allocatemlpmemory(noMlp &m)
{
    modelconfig &model = m.modeldata;

    getmem(m.d_weights, m.weightbuffersize * sizeof(float), "device weights");
    getmem(m.column_major_weights, m.weightbuffersize * sizeof(float), "device column-major weights");
    getmem(m.d_bias, m.biasbuffersize * sizeof(float), "device bias");
    getmem(m.d_nodevals, static_cast<size_t>(model.batchsize) * m.nodedatabuffersize * sizeof(float), "device node values");
    getmem(m.d_preact, static_cast<size_t>(model.batchsize) * m.nodedatabuffersize * sizeof(float), "device preactivations");
    getmem(m.d_delta, static_cast<size_t>(model.batchsize) * m.nodedatabuffersize * sizeof(float), "device deltas");
    const size_t input_capacity = static_cast<size_t>(model.batchsize) * model.node_in;
    const size_t target_capacity = static_cast<size_t>(model.batchsize) * model.node_out;
        
    getmem(m.d_inputs, input_capacity * sizeof(float), "device inputs");
    getmem(m.d_target, target_capacity * sizeof(float), "device targets");
    getmem(m.d_inputs_grad, input_capacity * sizeof(float), "device input gradients");

    getmem(m.weights_grad, m.weightbuffersize * sizeof(float), "device weights gradients");
    getmem(m.bias_grad, m.biasbuffersize * sizeof(float), "device bias gradients");


    memset(m.weights_grad, 0, m.weightbuffersize * sizeof(float), "device weights gradients");
    memset(m.bias_grad, 0, m.biasbuffersize * sizeof(float), "device bias gradients");

    memCopy(m.d_weights, m.host_weights_array.data(), m.weightbuffersize * sizeof(float), cudaMemcpyHostToDevice, "weights to device");
    memCopy(m.d_bias, m.host_bias_array.data(), m.biasbuffersize * sizeof(float), cudaMemcpyHostToDevice, "bias to device");




    return true;
}
