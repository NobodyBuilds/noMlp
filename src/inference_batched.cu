#include <cuda.h>
#include "noMlp.h"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include "activations.h"
#include <algorithm>
#include "softmax.cuh"



__global__ void solvelayersbatchinf(const int n, const int nin, const int w, const int d, const int b, const int p, bool isout, const float *__restrict__ dWeights, const float *__restrict__ dBias,  float *dNodeData, const int nodedatasize, int activation_type,
								 const float *__restrict__ input, bool isFirstLayer, int curbatch)
{
	extern __shared__ float smem[];
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int TM = blockDim.y;
	int TN = blockDim.x;
	int TK = 64;
	int tx = threadIdx.x;
	int ty = threadIdx.y;

	float *s_input = smem;
	float *s_weights = smem + TM * TK;

	float value = (i < n) ? dBias[b + i] : 0.0f;
	for (int tile = 0; tile < (nin + TK - 1)/TK; tile++)
	{

		for (int k = tx; k < TK; k += TN)
		{
			const int inputCol = tile * TK + k;
			if (inputCol < nin && j < curbatch)
				s_input[ty * TK + k] = isFirstLayer
										   ? input[j * nin + inputCol]
										   : dNodeData[j * nodedatasize + p + inputCol];
			else
				s_input[ty * TK + k] = 0.0f;
		}

		for (int r = ty; r < TK; r += TM)
		{
			int weightRow = tile * TK + r;

			if (weightRow < nin && i < n)
			{
				s_weights[r * TN + tx] =
					dWeights[w + weightRow * n + i];
			}
			else
			{
				s_weights[r * TN + tx] = 0.0f;
			}
		}
		__syncthreads();

		for (int k = 0; k < TK; k++)
		{
			value += s_input[ty * TK + k] * s_weights[k * TN + tx];
		}
		__syncthreads();
	}
	if (i < n && j < curbatch)
	{
		int off = j * nodedatasize + d;

		
		dNodeData[off + i] = isout ? value : activation(value, activation_type);
	}
}




bool runnetinf(int curBatch, noMlp &m)
{
	int n = m.layers[0].node_out;
	int threads = n > 512 ? 512 : n;

	int l1blocks = (n + threads - 1) / threads;
	int w = m.layers[0].weight_index;
	dim3 grid(l1blocks, curBatch);

	
	for (int l = 0; l < m.layers.size(); l++)
    {
        int n = m.layers[l].node_out;

        int nin = l == 0 ? m.layers[l].node_in : m.layers[l - 1].node_out;
        int wl = m.layers[l].weight_index;
        int d = m.layers[l].nodedata_index;
        int b = m.layers[l].bias_index;
        int p = l == 0 ? 0 : m.layers[l - 1].nodedata_index;

        bool isout = (l == m.layers.size() - 1);
        dim3 block(32, 16);

        int TM = block.y;
        int TN = block.x;
        int TK = 64;

        dim3 grid(
            (n + TN - 1) / TN,
            (curBatch + TM - 1) / TM);

        size_t smem_bytes =
            (TM * TK + TK * TN) * sizeof(float);
        solvelayersbatchinf<<<grid, block, smem_bytes>>>(m.layers[l].node_out, nin, wl, d, b, p, isout, m.d_weights, m.d_bias, m.d_nodevals, m.nodedatabuffersize, m.activationInt, m.d_inputs, l == 0, curBatch);
    }

	return true;
}

std::vector<float> noMlp::inference_batch(std::vector<float> &inputs)
{

	active_input_ptr = nullptr;
inusebatchsize = 0;

	if(inputs.size() <= 0){
	
		printf("nomlp: input size shouldn't be zero or negative ,inputs size: (%d)\n", static_cast<int>(inputs.size()));
		return {};
	}

	
	if (layers.empty()  || modeldata.batchsize <= 0 ||
		d_inputs == nullptr || d_weights == nullptr ||
		d_bias == nullptr || d_nodevals == nullptr)
	{
		printf("nomlp: initialize the model and its buffers before inference_batch()\n");
		return {};
	}

	int datasize = static_cast<int>(inputs.size() / modeldata.node_in); // independent datasize ,allows any n inference samples to be processed, not just the original training dataset size
	int numbatches = (datasize + modeldata.batchsize - 1) / modeldata.batchsize;

	std::vector<float> batchInputs;

	try
	{
		batchInputs.resize(static_cast<size_t>(modeldata.batchsize) * modeldata.node_in);
	}
	catch (const std::exception &error)
	{
		printf("nomlp: could not allocate batch buffers: %s\n", error.what());
		return {};
	}
	for (int step = 0; step < numbatches; step++)
	{
		int curbatch = std::min(modeldata.batchsize, datasize - step * modeldata.batchsize);
		for (int b = 0; b < curbatch; ++b)
		{
			// no shuffling, just copy the inputs for the inference batch
			// keeping the original order of the inputs to match the expected output order
			const int sample = step * modeldata.batchsize + b;
			const size_t sourceOffset = static_cast<size_t>(sample) * modeldata.node_in;
			const size_t batchOffset = static_cast<size_t>(b) * modeldata.node_in;
			std::copy_n(inputs.data() + sourceOffset, modeldata.node_in, batchInputs.data() + batchOffset);
		}

		const size_t inputBytes = static_cast<size_t>(curbatch) * modeldata.node_in * sizeof(float);

		cudaError_t err = cudaMemcpy(d_inputs, batchInputs.data(), inputBytes, cudaMemcpyHostToDevice);
		if (!geterror("copy input batch to device", err))
			return {};
		if (!runnetinf(curbatch, *this))
			return {};

			if(this->modeldata.output_mode==outputmode::softmaxCrossEntrophy){
			applySoftmax(*this,curbatch);
		}

		// after each batch inference, copy the outputs back to host_outputs

		size_t hostoutputsize = static_cast<size_t>(inputs.size() / modeldata.node_in) * modeldata.node_out;
		host_outputs.resize(hostoutputsize); // resize host_outputs to hold all outputs for the entire dataset

		const size_t outputRowBytes =
			static_cast<size_t>(modeldata.node_out) * sizeof(float);

		err = cudaMemcpy2D(
			host_outputs.data() + static_cast<size_t>(step) * modeldata.batchsize * modeldata.node_out,
			outputRowBytes,
			d_nodevals + layers.back().nodedata_index,
			static_cast<size_t>(nodedatabuffersize) * sizeof(float),
			outputRowBytes,
			curbatch,
			cudaMemcpyDeviceToHost);
		if (!geterror("copy output batch to host", err))
			return {};
	}

	return this->host_outputs;
}
