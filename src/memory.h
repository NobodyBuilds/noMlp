#pragma once
#include "noMlp.h"
#include <vector>
#include "globals.h"
#include <cuda_runtime.h>

inline bool allocatemlpmemory(noMlp &m)
{
    const auto &model = m.modeldata;
    const std::size_t element_size = sizeoffp(m.precision());
    const std::size_t node_count = static_cast<std::size_t>(model.batchsize) * m.nodedatabuffersize;
    const std::size_t input_count = static_cast<std::size_t>(model.batchsize) * model.node_in;
    const std::size_t output_count = static_cast<std::size_t>(model.batchsize) * model.node_out;
    const std::size_t weight_bytes = m.weightbuffersize * element_size;
    const std::size_t bias_bytes = m.biasbuffersize * element_size;
    const auto loss_size = dispatch_precision(m.precision(), [&]<typename fp> {
        return sizeof(ComputeType<fp>);
    });

    if (!getmem(m.d_weights, weight_bytes, "device weights") ||
        !getmem(m.column_major_weights, weight_bytes, "device column-major weights") ||
        !getmem(m.d_bias, bias_bytes, "device bias") ||
        !getmem(m.d_nodevals, node_count * element_size, "device node values") ||
        !getmem(m.d_preact, node_count * element_size, "device preactivations") ||
        !getmem(m.d_outputs, output_count * sizeof(float), "float device API outputs") ||
        !getmem(m.d_inputs, input_count * element_size, "device inputs") ||
        !getmem(m.d_target, output_count * element_size, "device targets") ||
        !getmem(m.d_delta, node_count * element_size, "device deltas") ||
        !getmem(m.d_inputs_grad, input_count * element_size, "device input gradients") ||
        !getmem(m.weights_grad, weight_bytes, "device weight gradients") ||
        !getmem(m.bias_grad, bias_bytes, "device bias gradients") ||
        !getmem(m.colum_index, m.weightbuffersize * sizeof(int), "column indices") ||
        !getmem(m.d_loss, loss_size, "device batch loss") ||
        !memset(m.weights_grad, 0, weight_bytes, "device weight gradients") ||
        !memset(m.bias_grad, 0, bias_bytes, "device bias gradients"))
        return false;

    return dispatch_precision(m.precision(), [&]<typename fp> {
        return copy_from_host<fp>(m.d_weights, m.host_weights_array.data(), m.weightbuffersize, "weights to device") &&
               copy_from_host<fp>(m.d_bias, m.host_bias_array.data(), m.biasbuffersize, "bias to device") &&
               convert_weights_to_column_major(m);
    });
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
    if (!freemem(d_loss, "device batch loss")) success = false;
    if (!freemem(device_api_input_grad_, "float device API input gradients")) success = false;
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
    inusebatchsize = 0;
    precision_ = floatType::FP32;
    modeldata = modelconfig{};
    iscolumn_indices_initilized = false;
}
