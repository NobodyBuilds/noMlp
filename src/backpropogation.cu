#include "noMlp.h"
#include "backpropkernels.cuh"
#include "precision.cuh"

template <typename fp>
__global__ void input_grads(
	int nin, int nout, int nodedatasize, const void *__restrict__ d_delta,
	const void *__restrict__ d_weights, void *__restrict__ d_inputs_grad)
{
	const fp *delta = static_cast<const fp *>(d_delta);
	const fp *weights = static_cast<const fp *>(d_weights);
	fp *inputs_grad = static_cast<fp *>(d_inputs_grad);

	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	int batch = blockIdx.y;

	if (idx >= nin)
		return;

	using Compute = ComputeType<fp>;
	Compute grad_sum = 0;
	for (int j = 0; j < nout; ++j)
	{
		int delta_index = batch * nodedatasize + j;
		int weight_index = j * nin + idx;
		grad_sum += static_cast<Compute>(delta[delta_index]) * static_cast<Compute>(weights[weight_index]);
	}
	inputs_grad[batch * nin + idx] = static_cast<fp>(grad_sum);
}

template <typename fp>
bool launch_backward(noMlp &m, int curbatch, const void *targets, bool external_gradient)
{
    if (!launchcompute_delta<fp>(m, curbatch, targets, external_gradient))
        return false;

    const int nin = m.layers.front().node_in;
    const int threads = nin >= 1024 ? 1024 : nin >= 512 ? 512 : nin >= 256 ? 256 :
                        nin >= 128 ? 128 : nin >= 64 ? 64 : 32;
    const dim3 grid((nin + threads - 1) / threads, curbatch);
    input_grads<fp><<<grid, threads>>>(nin, m.layers.front().node_out, m.nodedatabuffersize,
                                       m.d_delta, m.column_major_weights, m.d_inputs_grad);
    if (!geterror("launch input gradients", cudaGetLastError()))
        return false;

    for (int l = m.layers_count - 1; l >= 0; --l)
    {
        const auto &layer = m.layers[l];
        const int previous = l == 0 ? 0 : m.layers[l - 1].nodedata_index;
        const dim3 biasThreads(32, 16);
        const int biasBlocks = (layer.node_out + biasThreads.x - 1) / biasThreads.x;
        const auto biasShared = static_cast<std::size_t>(biasThreads.x) * biasThreads.y *
                                sizeof(ComputeType<fp>);
        accumulate_grad_bias<fp><<<biasBlocks, biasThreads, biasShared>>>(
            layer.node_out, layer.nodedata_index, layer.bias_index, m.d_delta,
            m.nodedatabuffersize, curbatch, m.bias_grad);
        if (!geterror("launch bias gradients", cudaGetLastError()))
            return false;

        const dim3 weightThreads(32, 32);
        const dim3 weightBlocks((layer.node_out + weightThreads.x - 1) / weightThreads.x,
                                (layer.node_in + weightThreads.y - 1) / weightThreads.y);
        acumulate_grad_weights<fp><<<weightBlocks, weightThreads>>>(
            layer.node_out, layer.node_in, l, layer.weight_index, layer.nodedata_index, previous,
            m.d_delta, m.active_input_ptr, m.d_nodevals, m.nodedatabuffersize, curbatch, m.weights_grad);
        if (!geterror("launch weight gradients", cudaGetLastError()))
            return false;
    }
    return true;
}

std::vector<float> noMlp::backward(const std::vector<float> &targets, int batchsize, bool external_gradient)
{
    const int curbatch = batchsize == -1 ? modeldata.batchsize : batchsize;
    if (active_input_ptr == nullptr || curbatch <= 0 || curbatch != inusebatchsize ||
        curbatch > modeldata.batchsize || targets.size() != static_cast<std::size_t>(curbatch) * modeldata.node_out)
        return {};

    const bool success = dispatch_precision(precision(), [&]<typename fp> {
        if (!copy_from_host<fp>(d_target, targets.data(), targets.size(), "copy backward targets") ||
            !launch_backward<fp>(*this, curbatch, d_target, external_gradient))
            return false;

        const auto count = static_cast<std::size_t>(curbatch) * modeldata.node_in;
        host_weights_array.resize(count);
        return copy_to_host<fp>(host_weights_array.data(), d_inputs_grad, count, 1, count, 0,
                                "copy input gradients");
    });
    if (!success)
        return {};

    accumulated_samples += curbatch;
    return host_weights_array;
}

float *noMlp::backward_device(float *targets, int batchsize, bool external_gradient)
{
    const int curbatch = batchsize == -1 ? modeldata.batchsize : batchsize;
    if (targets == nullptr || active_input_ptr == nullptr || curbatch <= 0 ||
        curbatch > modeldata.batchsize || curbatch != inusebatchsize)
        return nullptr;

    float *result = dispatch_precision(precision(), [&]<typename fp>() -> float * {
        const void *model_targets = targets;
        if constexpr (!std::is_same_v<fp, float>)
        {
            if (!convert_device<fp, float>(d_target, targets, modeldata.node_out, curbatch,
                                           modeldata.node_out, 0))
                return nullptr;
            model_targets = d_target;
        }
        if (!launch_backward<fp>(*this, curbatch, model_targets, external_gradient))
            return nullptr;
        if constexpr (std::is_same_v<fp, float>)
            return static_cast<float *>(d_inputs_grad);
        else
        {
            if (!convert_device<float, fp>(device_api_input_grad_, d_inputs_grad, modeldata.node_in,
                                           curbatch, modeldata.node_in, 0))
                return nullptr;
            return device_api_input_grad_;
        }
    });

    if (result != nullptr)
    {
        accumulated_samples += curbatch;
        active_input_ptr = nullptr;
        inusebatchsize = 0;
    }
    return result;
}
