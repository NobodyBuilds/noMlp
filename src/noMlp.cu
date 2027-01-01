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
    else if (model.activation == activationType::silu)
         m.activationInt = 4;    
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

    size_t freeVRAM, totalVRAM;

   cudaMemGetInfo(&freeVRAM, &totalVRAM);

   size_t usedVRAM = totalVRAM - freeVRAM;

   printf(" VRAM usage: %.2f MB/%.2f MB\n", usedVRAM/ (1024.0 * 1024), totalVRAM/ (1024.0 * 1024));
    
}

   

  







