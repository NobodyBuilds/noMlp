#include "noMlp.h"
#include "globals.h"
#include "layers.h"
#include "wb.h"
#include <cuda_runtime.h>
#include <vector>
#include <iostream>
#include <string>
#include <cstdio>
#include <exception>
#include <utility>
#include "adam.h"
#include "memory.h"








bool setmodelactivation(noMlp& m) {
    modelconfig& model = m.modeldata;

    if (model.activation == activationType::tanh)
        m.activationInt = 1;
    else if (model.activation == activationType::relu)
        m.activationInt = 2;
    else if (model.activation == activationType::leakyRelu)
        m.activationInt = 3;
    else
    {
        printf("nomlp: unsupported activation ,use only provided by activationType enum\n");
        return false;
    }

   
    return true;
}

void noMlp::init(modelconfig& model ){
    modelconfig config;
    try {
        config = model;
    } catch (const std::exception &error) {
        printf("nomlp: could not copy model configuration: %s\n", error.what());
        return;
    }
    close();
    if (d_inputs != nullptr || d_target != nullptr || d_weights != nullptr ||
        d_bias != nullptr || d_nodevals != nullptr || d_preact != nullptr ||
        d_delta != nullptr || adam_weights != nullptr ||
        adam_bias != nullptr) {
        printf("nomlp: could not release existing buffers; initialization stopped\n");
        return;
    }
    modeldata = std::move(config);
    if (modeldata.network.size() >= 2 &&
        (modeldata.node_in !=modeldata.network.front() || modeldata.node_out != modeldata.network.back())) {
        printf("nomlp: model input/output sizes must match the network endpoints\n");
        return;
    }
    if ( modeldata.batchsize <= 0) {
        printf("nomlp: batch size must be positive\n");
        return;
    }

    modeldata.node_in = config.network.front();
    modeldata.node_out = config.network.back();

    try {
        if (!initlayers(modeldata.network, *this)) return;
        host_outputs.resize(modeldata.node_out);
        if (!setmodelactivation(*this)) {
            close();
            return;
        }
        initWB(*this);
    } catch (const std::exception &error) {
        printf("nomlp: model initialization failed: %s\n", error.what());
        close();
        return;
    }
    if (!allocatemlpmemory(*this)) {
        close();
        return;
    }
    if (!initadam(*this)) {
        close();
        return;
    }
    
}

   

  




void noMlp::close(){




    
    if (!freemem(d_inputs,"device inputs")) return;
    if (!freemem(d_target,"device targets")) return;
    if (!freemem(d_weights,"device weights")) return;
    if (!freemem(d_bias,"device bias")) return;
    if (!freemem(d_nodevals,"device node values")) return;
    if (!freemem(d_preact,"device preactivations")) return;
    if (!freemem(d_delta,"device deltas")) return;
    if (!freemem(d_inputs_grad,"device input gradients")) return;
    if (!freemem(weights_grad,"device weights gradients")) return;
    if (!freemem(bias_grad,"device bias gradients")) return;
    if (!freemem(column_major_weights,"device column-major weights")) return;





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
}




