#include <cuda.h>
#include "noMlp.h"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include "activations.h"
#include <algorithm>
#include "softmax.cuh"
#include "precision.h"



template <typename fp>
__global__ void solvelayersbatchinf(const int n, const int nin, const int w, const int d, const int b, const int p, bool isout, const void *__restrict__ dWeights, const void *__restrict__ dBias,  void *dNodeData, const int nodedatasize, int activation_type,
								 const void *__restrict__ input, bool isFirstLayer, int curbatch)
{
	const fp *dWeights_ptr = static_cast<const fp *>(dWeights);
	const fp *dBias_ptr = static_cast<const fp *>(dBias);
	fp *dNodeData_ptr = static_cast<fp *>(dNodeData);
	const fp *input_ptr = static_cast<const fp *>(input);

	extern __shared__ __align__(alignof(double)) unsigned char shared[];
	fp *smem = reinterpret_cast<fp *>(shared);
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int TM = blockDim.y;
	int TN = blockDim.x;
	int TK = 64;
	int tx = threadIdx.x;
	int ty = threadIdx.y;

	fp *s_input = smem;
	fp *s_weights = smem + TM * TK;

	using Compute = ComputeType<fp>;
	Compute value = i < n ? static_cast<Compute>(dBias_ptr[b + i]) : Compute{0};
	for (int tile = 0; tile < (nin + TK - 1)/TK; tile++)
	{

		for (int k = tx; k < TK; k += TN)
		{
			const int inputCol = tile * TK + k;
			if (inputCol < nin && j < curbatch)
				s_input[ty * TK + k] = isFirstLayer
										   ? input_ptr[j * nin + inputCol]
										   : dNodeData_ptr[j * nodedatasize + p + inputCol];
			else
				s_input[ty * TK + k] = 0.0f;
		}

		for (int r = ty; r < TK; r += TM)
		{
			int weightRow = tile * TK + r;

			if (weightRow < nin && i < n)
			{
				s_weights[r * TN + tx] =
					dWeights_ptr[w + weightRow * n + i];
			}
			else
			{
				s_weights[r * TN + tx] = 0.0f;
			}
		}
		__syncthreads();

		for (int k = 0; k < TK; k++)
		{
			value += static_cast<Compute>(s_input[ty * TK + k]) *
			         static_cast<Compute>(s_weights[k * TN + tx]);
		}
		__syncthreads();
	}
	if (i < n && j < curbatch)
	{
		int off = j * nodedatasize + d;


		dNodeData_ptr[off + i] = static_cast<fp>(isout ? value : activation(value, activation_type));
	}
}




template <typename fp>
bool runnetinf(int curBatch, noMlp &m)
{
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
            (TM * TK + TK * TN) * sizeof(fp);
        solvelayersbatchinf<fp><<<grid, block, smem_bytes>>>(m.layers[l].node_out, nin, wl, d, b, p, isout, m.d_weights, m.d_bias, m.d_nodevals, m.nodedatabuffersize, m.activationInt, m.d_inputs, l == 0, curBatch);
        if (!geterror("launch inference layer", cudaGetLastError()))
            return false;
    }

    if (m.modeldata.output_mode == outputmode::softmaxCrossEntrophy)
        return applySoftmax<fp>(m, curBatch);
    return true;
}

std::vector<float> noMlp::inference_batch(std::vector<float> &inputs)
{
    active_input_ptr = nullptr;
    inusebatchsize = 0;
    if (layers.empty() || modeldata.batchsize <= 0 || inputs.empty() ||
        inputs.size() % modeldata.node_in != 0)
    {
        printf("nomlp: inference_batch needs an initialized model and complete input samples\n");
        return {};
    }

    const std::size_t samples = inputs.size() / modeldata.node_in;
    const std::size_t width = modeldata.node_out;
    const std::size_t capacity = modeldata.batchsize;
    host_outputs.resize(samples * width);

    const bool success = dispatch_precision(precision(), [&]<typename fp> {
        for (std::size_t start = 0; start < samples; start += capacity)
        {
            const int curbatch = static_cast<int>(std::min(capacity, samples - start));
            if (!copy_from_host<fp>(d_inputs, inputs.data() + start * modeldata.node_in,
                                    static_cast<std::size_t>(curbatch) * modeldata.node_in, "copy inference inputs") ||
                !runnetinf<fp>(curbatch, *this) ||
                !copy_to_host<fp>(host_outputs.data() + start * width, d_nodevals, width, curbatch,
                                  nodedatabuffersize, layers.back().nodedata_index, "copy inference outputs"))
                return false;
        }
        return true;
    });
    if (!success)
        return {};
    return host_outputs;
}
