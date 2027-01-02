#include "noMlp.h"
#include "precision.cuh"
#include "train_batch.cuh"

std::vector<float> noMlp::forward(const std::vector<float> &inputs, int batchsize)
{
    inusebatchsize = 0;
    active_input_ptr = nullptr;
    const int curbatch = batchsize == -1 ? modeldata.batchsize : batchsize;
    if (curbatch <= 0 || curbatch > modeldata.batchsize || layers.empty() ||
        inputs.size() != static_cast<std::size_t>(modeldata.node_in) * curbatch)
    {
        printf("nomlp: forward needs a valid batch of batchsize * node_in inputs\n");
        return {};
    }

    const bool success = dispatch_precision(precision(), [&]<typename fp> {
        if (!copy_from_host<fp>(d_inputs, inputs.data(), inputs.size(), "copy forward inputs") ||
            !launch_forward<fp>(*this, curbatch, d_inputs))
            return false;

        host_outputs.resize(static_cast<std::size_t>(curbatch) * modeldata.node_out);
        return copy_to_host<fp>(host_outputs.data(), d_nodevals, modeldata.node_out, curbatch,
                                nodedatabuffersize, layers.back().nodedata_index, "copy forward outputs");
    });
    if (!success)
        return {};

    active_input_ptr = d_inputs;
    inusebatchsize = curbatch;
    return host_outputs;
}

float *noMlp::forward_device(float *inputs, int batchsize)
{
    inusebatchsize = 0;
    active_input_ptr = nullptr;
    const int curbatch = batchsize == -1 ? modeldata.batchsize : batchsize;
    if (inputs == nullptr || curbatch <= 0 || curbatch > modeldata.batchsize ||
        layers.empty() || d_outputs == nullptr)
        return nullptr;

    return dispatch_precision(precision(), [&]<typename fp>() -> float * {
        const void *model_inputs = inputs;
        if constexpr (!std::is_same_v<fp, float>)
        {
            if (!convert_device<fp, float>(d_inputs, inputs, modeldata.node_in, curbatch,
                                           modeldata.node_in, 0))
                return nullptr;
            model_inputs = d_inputs;
        }
        if (!launch_forward<fp>(*this, curbatch, model_inputs))
            return nullptr;

        const int offset = layers.back().nodedata_index;
        const int width = modeldata.node_out;
        float *result = static_cast<float *>(d_outputs);
        if constexpr (std::is_same_v<fp, float>)
        {
            auto *source = static_cast<float *>(d_nodevals) + offset;
            if (nodedatabuffersize == width)
                result = source;
            else if (!geterror("copy device outputs", cudaMemcpy2DAsync(
                         result, width * sizeof(float), source, nodedatabuffersize * sizeof(float),
                         width * sizeof(float), curbatch, cudaMemcpyDeviceToDevice)))
                return nullptr;
        }
        else if (!convert_device<float, fp>(result, d_nodevals, width, curbatch, nodedatabuffersize, offset))
            return nullptr;

        active_input_ptr = model_inputs;
        inusebatchsize = curbatch;
        return result;
    });
}
