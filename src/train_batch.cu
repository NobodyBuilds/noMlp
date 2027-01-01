#include "noMlp.h"
#include "globals.h"
#include "activations.h"
#include "backpropbatched.h"

#include <cuda_runtime.h>
#include <iostream>
#include <device_launch_parameters.h>
#include <algorithm>
#include <random>
#include <cmath>
#include <exception>
#include "softmax.cuh"
#include "train_batch.cuh"

__device__ float loss = 0.0f;
__global__ void getloss(int curBatch, const float *dNodeData, const float *dTarget,
						int d, int outputCount, int nodedatasize, bool issoftmax)
{
	if (blockIdx.x != 0 || threadIdx.x != 0)
		return;

	for (int b = 0; b < curBatch; ++b)
	{
		int off = b * nodedatasize + d;
		int targetOff = b * outputCount;

		for (int i = 0; i < outputCount; ++i)
		{
			float p = dNodeData[off + i];
			float y = dTarget[targetOff + i];

			if (issoftmax)
			{
				loss += -y * logf(fmaxf(p, 1e-7f));
			}
			else
			{
				float diff = p - y;
				loss += 0.5f * diff * diff;
			}
		}
	}
}

__global__ void solvelayersbatch(const int n, const int nin, const int w, const int d, const int b, const int p, bool isout, const float *__restrict__ dWeights, const float *__restrict__ dBias, float *preact, float *dNodeData, const int nodedatasize, int activation_type,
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

		preact[off + i] = value;
		dNodeData[off + i] = isout ? value : activation(value, activation_type);
	}
}

bool runnet(int curBatch, noMlp &m)
{

	for (int l = 0; l < m.layers.size(); l++)
	{
		int n = m.layers[l].node_out;

		int nin = l == 0 ? m.layers[l].node_in : m.layers[l - 1].node_out;
		int wl = m.layers[l].weight_index;
		int d = m.layers[l].nodedata_index;
		int b = m.layers[l].bias_index;
		int p = l == 0 ? 0 : m.layers[l - 1].nodedata_index;
		bool isFirstLayer = (l == 0);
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

		solvelayersbatch<<<grid, block, smem_bytes>>>(m.layers[l].node_out, nin, wl, d, b, p, isout, m.d_weights, m.d_bias, m.d_preact, m.d_nodevals, m.nodedatabuffersize, m.activationInt, m.d_inputs, isFirstLayer, curBatch);
		if (!checkkernel("launch batch layer"))
			return false;
	}

	if (m.modeldata.output_mode == outputmode::softmaxCrossEntrophy)
	{
		applySoftmax(m, curBatch);
	}

	const layerstruct &outputLayer = m.layers[m.layers.size() - 1];
	bool issoftmax = m.modeldata.output_mode == outputmode::softmaxCrossEntrophy;
	getloss<<<1, 1>>>(curBatch, m.d_nodevals, m.d_target, outputLayer.nodedata_index, outputLayer.node_out, m.nodedatabuffersize, issoftmax);
	return checkkernel("launch batch loss");
}

std::mt19937 shuffleRng(1234);
void shuffleindices(noMlp &m, int ds)
{
	m.indices.resize(ds);

	for (int i = 0; i < ds; i++)
	{
		m.indices[i] = i;
	}
	std::shuffle(m.indices.begin(), m.indices.end(), shuffleRng);
}

float noMlp::train_batch(std::vector<float> &inputs, std::vector<float> &targets)
{
active_input_ptr = nullptr;
inusebatchsize = 0;
	if (modeldata.batchsize <= 1)
	{
		printf("nomlp: set batchsize more than 1 in noMlp.init()\n");
		return 0.0f;
	}
	if (modeldata.node_in <= 0 || modeldata.node_out <= 0)
	{
		printf("nomlp: set node_in and node_out more than 0 in noMlp.init()\n");
		return 0.0f;
	}
	if (inputs.size() <= 0 || targets.size() <= 0)
	{
		printf("nomlp: inputs and targets must be non-empty\n");
		return 0.0f;
	}
	int dataSize = inputs.size() / modeldata.node_in;
	if (inputs.size() % modeldata.node_in != 0 ||
		targets.size() != dataSize * modeldata.node_out)
	{
		return 0.0f;
	}

	if (first_itr)
	{
		const size_t expectedInputCount = static_cast<size_t>(dataSize) * modeldata.node_in;
		const size_t expectedTargetCount = static_cast<size_t>(dataSize) * modeldata.node_out;
		if (inputs.size() != expectedInputCount || targets.size() != expectedTargetCount)
		{
			printf("nomlp: train_batch expects datasize * node_in inputs and datasize * node_out targets\n");
			return 0.0f;
		}
		if constexpr (nomlp_debug)
		{
			for (float input : inputs)
			{
				if (!std::isfinite(input))
				{
					printf("nomlp: inputs must contain finite values\n");
					return 0.0f;
				}
			}
			for (float target : targets)
			{
				if (!std::isfinite(target))
				{
					printf("nomlp: targets must contain finite values\n");
					return 0.0f;
				}
			}
		}

		try
		{
			batchInputs.resize(static_cast<size_t>(modeldata.batchsize) * modeldata.node_in);
			batchTargets.resize(static_cast<size_t>(modeldata.batchsize) * modeldata.node_out);
		}
		catch (const std::exception &error)
		{
			printf("nomlp: could not allocate batch buffers: %s\n", error.what());
			return 0.0f;
		}

		// run data checking only once to avoid performance penalty on subsequent calls
	}

	int numbatches = (dataSize + modeldata.batchsize - 1) / modeldata.batchsize;
	try
	{
		shuffleindices(*this, dataSize);
	}
	catch (const std::exception &error)
	{
		printf("nomlp: could not allocate batch indices: %s\n", error.what());
		return 0.0f;
	}
	float zero = 0.0f;
	if (!geterror("reset batch loss", cudaMemcpyToSymbol(loss, &zero, sizeof(float))))
		return 0.0f;
	float h_loss = 0.0f;

	for (int step = 0; step < numbatches; step++)
	{
		int curbatch = std::min(modeldata.batchsize, dataSize - step * modeldata.batchsize);
		for (int b = 0; b < curbatch; ++b)
		{
			const int sample = indices[step * modeldata.batchsize + b];
			const size_t sourceOffset = static_cast<size_t>(sample) * modeldata.node_in;
			const size_t batchOffset = static_cast<size_t>(b) * modeldata.node_in;
			std::copy_n(inputs.data() + sourceOffset, modeldata.node_in, batchInputs.data() + batchOffset);
			const size_t targetSourceOffset = static_cast<size_t>(sample) * modeldata.node_out;
			const size_t targetBatchOffset = static_cast<size_t>(b) * modeldata.node_out;
			std::copy_n(targets.data() + targetSourceOffset, modeldata.node_out, batchTargets.data() + targetBatchOffset);
		}

		const size_t inputBytes = static_cast<size_t>(curbatch) * modeldata.node_in * sizeof(float);
		const size_t targetBytes = static_cast<size_t>(curbatch) * modeldata.node_out * sizeof(float);

		cudaError_t err = cudaMemcpy(d_inputs, batchInputs.data(), inputBytes, cudaMemcpyHostToDevice);
		if (!geterror("copy input batch to device", err))
			return 0.0f;

		err = cudaMemcpy(d_target, batchTargets.data(), targetBytes, cudaMemcpyHostToDevice);
		if (!geterror("copy target batch to device", err))
			return 0.0f;

		if (!runnet(curbatch, *this))
			return 0.0f;

		if (!backpropogationbatch(curbatch, *this))
			return 0.0f;
	}

	h_loss = 0.0f;
	if (!geterror("memcpy batch loss", cudaMemcpyFromSymbol(&h_loss, loss, sizeof(float))))
		return 0.0f;

	if (first_itr)
		first_itr = false;

	return h_loss / (dataSize);
}
