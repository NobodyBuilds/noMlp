#include "noMlp.h"
#include "globals.h"
#include "activations.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include "adam.h"
#include "backpropkernels.cuh"
#include <cmath>
#include <vector>

__global__ void input_grads(int nin, int nout, int batchsize, int nodedatasize, const float *__restrict__ d_delta, const float *__restrict__ d_weights, float *__restrict__ d_inputs_grad)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	int batch = blockIdx.y;

	if (idx >= nin)
		return;

	float grad_sum = 0.0f;
	for (int j = 0; j < nout; ++j)
	{
		int delta_index = batch * nodedatasize + j;
		int weight_index = j * nin + idx;
		grad_sum += d_delta[delta_index] * d_weights[weight_index];
	}
	d_inputs_grad[batch * nin + idx] = grad_sum;
}

std::vector<float> noMlp::backward(const std::vector<float> &targets, int batchsize, bool externeal_gradient)
{

	int curbatch = batchsize == -1 ? modeldata.batchsize : batchsize;
	if (curbatch > modeldata.batchsize || inusebatchsize != curbatch)
	{
		printf("the batchsize is larger than the model initilized batchsize , the bactchsize should be less than or equal to the model batchsize \n");
		return {};
	}

	if (targets.size() != curbatch * modeldata.node_out)
	{
		printf("invalid targets size \n");
		return {};
	}

	noMlp &m = *this;
	if (curbatch <= 0 || m.layers.empty() || m.d_delta == nullptr ||
		m.d_weights == nullptr || m.d_bias == nullptr || m.d_target == nullptr ||
		m.d_inputs == nullptr || m.d_nodevals == nullptr || m.d_preact == nullptr ||
		m.adam_weights == nullptr || m.adam_bias == nullptr)
	{
		printf("nomlp: invalid model state for  backward\n");
		return {};
	}
	size_t bytes = (curbatch * modeldata.node_out) * sizeof(float);

	if (!geterror(" gradient copy to device ", cudaMemcpy(d_target, targets.data(), bytes, cudaMemcpyHostToDevice)))
	{
		return {};
	}

	int threads = 1024;

	for (int l = m.layers_count - 1; l >= 0; l--)
	{

		int d = m.layers[l].nodedata_index;
		int n = m.layers[l].node_out;
		int l1out = 0, l1w = 0, l1d = 0, l1nin = 0;

		if (l < m.layers_count - 1)
		{
			l1out = m.layers[l + 1].node_out;
			l1w = m.layers[l + 1].weight_index;
			l1d = m.layers[l + 1].nodedata_index;
			l1nin = m.layers[l + 1].node_in;
		}

		bool outlayer = (l == m.layers_count - 1) ? 1 : 0;

		if (!outlayer)
		{

			size_t layer_weight_size = l1nin * l1out;
			convertr2c<<<(layer_weight_size + 255) / 256, 256>>>(m.d_weights, m.column_major_weights, layer_weight_size, m.layers[l + 1].weight_index, m.layers[l + 1].node_out, l1nin);
		}

		bool softmax = modeldata.output_mode == outputmode::softmaxCrossEntrophy;

		threads = n > 1024 ? 1024 : n > 512 ? 512
											: 256;
		int blocks = (n + threads - 1) / threads;
		dim3 deltaGrid(blocks, curbatch);
		compute_delta<<<deltaGrid, threads>>>(n, d, l1out, l1w, l1nin, l1d, outlayer, m.d_nodevals, m.d_delta, m.column_major_weights, m.d_target, m.d_preact, m.nodedatabuffersize, m.activationInt, externeal_gradient, softmax);
	}
	int nin = m.layers[0].node_in;
	threads = nin > 1024 ? 1024 : nin > 512 ? 512
											: 256;
	dim3 grid((nin + threads - 1) / threads, curbatch);

	const int firstWeights = nin * m.layers[0].node_out;
	convertr2c<<<(firstWeights + 255) / 256, 256>>>(m.d_weights, m.column_major_weights,
													firstWeights, m.layers[0].weight_index, m.layers[0].node_out, nin);

	input_grads<<<grid, threads>>>(nin, m.layers[0].node_out, curbatch, m.nodedatabuffersize, m.d_delta, m.column_major_weights, m.d_inputs_grad);

	for (int l = layers_count - 1; l >= 0; l--)
	{
		const int nin = layers[l].node_in;
		const int l1d = l == 0 ? 0 : layers[l - 1].nodedata_index;
		const int lw = layers[l].weight_index;
		const int d = layers[l].nodedata_index;
		const int lb = layers[l].bias_index;

		const dim3 biasThreads(32, 16);
		const int biasBlocks = (layers[l].node_out + biasThreads.x - 1) / biasThreads.x;
		const std::size_t biasShared =
			static_cast<std::size_t>(biasThreads.x) * biasThreads.y * sizeof(float);
		accumulate_grad_bias<<<biasBlocks, biasThreads, biasShared>>>(
			layers[l].node_out, d, lb, d_delta, d_bias,
			nodedatabuffersize, curbatch, bias_grad);

		const dim3 weightThreads(32, 32);
		const dim3 weightBlocks(
			(layers[l].node_out + weightThreads.x - 1) / weightThreads.x,
			(nin + weightThreads.y - 1) / weightThreads.y);
		acumulate_grad_weights<<<weightBlocks, weightThreads>>>(
			layers[l].node_out, nin, l, lw, d, l1d,
			d_delta, d_inputs, d_weights, d_nodevals,
			nodedatabuffersize, curbatch, weights_grad);
	}

	host_weights_array.resize(curbatch * m.modeldata.node_in);

	if (!geterror("input gradients cpy to host", cudaMemcpy(host_weights_array.data(), d_inputs_grad, curbatch * m.modeldata.node_in * sizeof(float), cudaMemcpyDeviceToHost)))
	{
		return {};
	}

	accumulated_samples += curbatch;

	return host_weights_array;
}

float *noMlp::backward_device(float *targets, int batchsize, bool external_gradient)
{

	noMlp &m = *this;

	int curbatch = batchsize == -1 ? modeldata.batchsize : batchsize;
	if (curbatch > modeldata.batchsize || inusebatchsize != curbatch)
	{
		printf("the batchsize is larger than the model initilized batchsize , the bactchsize should be less than or equal to the model batchsize \n");
		return nullptr;
	}

	if (curbatch <= 0 || layers.empty() || d_delta == nullptr ||
		d_weights == nullptr || d_bias == nullptr || d_target == nullptr ||
		d_inputs == nullptr || d_nodevals == nullptr || d_preact == nullptr ||
		adam_weights == nullptr || adam_bias == nullptr)
	{
		printf("nomlp: invalid model state for  backward\n");
		return nullptr;
	}
	size_t bytes = (curbatch * modeldata.node_out) * sizeof(float);

	if(!geterror("target cpy to device", cudaMemcpyAsync(
		d_target,
		targets,
		bytes,
		cudaMemcpyDeviceToDevice))){
			return nullptr;
		}

	int threads = 1024;

	for (int l = layers_count - 1; l >= 0; l--)
	{

		int d = layers[l].nodedata_index;
		int n = layers[l].node_out;
		int l1out = 0, l1w = 0, l1d = 0, l1nin = 0;

		if (l < layers_count - 1)
		{
			l1out = layers[l + 1].node_out;
			l1w = layers[l + 1].weight_index;
			l1d = layers[l + 1].nodedata_index;
			l1nin = layers[l + 1].node_in;
		}
		bool outlayer = (l == m.layers_count - 1) ? 1 : 0;

		if (!outlayer)
		{

			size_t layer_weight_size = l1nin * l1out;
			convertr2c<<<(layer_weight_size + 255) / 256, 256>>>(m.d_weights, m.column_major_weights, layer_weight_size, m.layers[l + 1].weight_index, m.layers[l + 1].node_out, l1nin);
		}

		bool softmax = modeldata.output_mode == outputmode::softmaxCrossEntrophy;

		threads = n > 1024 ? 1024 : n > 512 ? 512
											: 256;
		int blocks = (n + threads - 1) / threads;
		dim3 deltaGrid(blocks, curbatch);
		compute_delta<<<deltaGrid, threads>>>(n, d, l1out, l1w, l1nin, l1d, outlayer, m.d_nodevals, m.d_delta, m.column_major_weights, m.d_target, m.d_preact, m.nodedatabuffersize, m.activationInt, external_gradient, softmax);
	}
	int nin = m.layers[0].node_in;
	threads = nin > 1024 ? 1024 : nin > 512 ? 512
											: 256;
	dim3 grid((nin + threads - 1) / threads, curbatch);

	const int firstWeights = nin * m.layers[0].node_out;
	convertr2c<<<(firstWeights + 255) / 256, 256>>>(m.d_weights, m.column_major_weights,
													firstWeights, m.layers[0].weight_index, m.layers[0].node_out, nin);

	input_grads<<<grid, threads>>>(nin, m.layers[0].node_out, curbatch, m.nodedatabuffersize, m.d_delta, m.column_major_weights, m.d_inputs_grad);

	for (int l = layers_count - 1; l >= 0; l--)
	{
		const int nin = layers[l].node_in;
		const int l1d = l == 0 ? 0 : layers[l - 1].nodedata_index;
		const int lw = layers[l].weight_index;
		const int d = layers[l].nodedata_index;
		const int lb = layers[l].bias_index;

		const dim3 biasThreads(32, 16);
		const int biasBlocks = (layers[l].node_out + biasThreads.x - 1) / biasThreads.x;
		const std::size_t biasShared =
			static_cast<std::size_t>(biasThreads.x) * biasThreads.y * sizeof(float);
		accumulate_grad_bias<<<biasBlocks, biasThreads, biasShared>>>(
			layers[l].node_out, d, lb, d_delta, d_bias,
			nodedatabuffersize, curbatch, bias_grad);

		const dim3 weightThreads(32, 32);
		const dim3 weightBlocks(
			(layers[l].node_out + weightThreads.x - 1) / weightThreads.x,
			(nin + weightThreads.y - 1) / weightThreads.y);
		acumulate_grad_weights<<<weightBlocks, weightThreads>>>(
			layers[l].node_out, nin, l, lw, d, l1d,
			d_delta, forward_device_input_ptr, d_weights, d_nodevals,
			nodedatabuffersize, curbatch, weights_grad);
	}

	accumulated_samples += curbatch;

	forward_device_input_ptr = nullptr;

	return;
}