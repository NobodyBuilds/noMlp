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
    if(!getmem(m.colum_index,m.weightbuffersize*sizeof(float),"column indices "))return false;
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

void noMlp::close(){



    bool success = true;
    
    if (!freemem(d_inputs,"device inputs")) success = false;
    if (!freemem(d_target,"device targets")) success = false;
    if (!freemem(d_weights,"device weights")) success = false;
    if (!freemem(d_bias,"device bias")) success = false;
    if (!freemem(d_nodevals,"device node values")) success = false;
    if (!freemem(d_preact,"device preactivations")) success = false;
    if (!freemem(d_delta,"device deltas")) success = false;
    if (!freemem(d_inputs_grad,"device input gradients")) success = false;
    if (!freemem(weights_grad,"device weights gradients")) success = false;
    if (!freemem(bias_grad,"device bias gradients")) success = false;
    if (!freemem(column_major_weights,"device column-major weights")) success = false;
    if (!freemem(d_outputs,"device outputs")) success = false;
    if (!freemem(colum_index,"column indices")) success = false;


    if (!success) {
        printf("nomlp: failed to free some device memory\n");
    }

active_input_ptr = nullptr;

    clearadam(*this);

    

    std::vector<layerstruct>().swap(layers);
    std::vector<float>().swap(host_outputs);
    std::vector<float>().swap(host_weights_array);
    std::vector<float>().swap(host_bias_array);
    std::vector<int>().swap(indices);
    layers_count = 0;
    weightbuffersize = 0;
    biasbuffersize = 0;
    nodedatabuffersize = 0;
    accumulated_samples = 0;
    activationInt = 0;
    first_itr = true;
    modeldata = modelconfig{};
    iscolumn_indices_initilized = false;
}


