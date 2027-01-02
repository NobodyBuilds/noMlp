#pragma once

#include <cuda_runtime.h>
#include "activations.h"
#include "precision.h"
#include "softmax.cuh"

template <typename fp>
static __global__ void solvelayersbatch(const int n, const int nin, const int w, const int d, const int b, const int p, bool isout, const void *__restrict__ dWeights, const void *__restrict__ dBias, void *preact, void *dNodeData, const int nodedatasize, int activation_type,
								 const void *__restrict__ input, bool isFirstLayer, int curbatch)
{
	const fp *dWeights_ptr = static_cast<const fp *>(dWeights);
	const fp *dBias_ptr = static_cast<const fp *>(dBias);
	fp *preact_ptr = static_cast<fp *>(preact);
	fp *dNodeData_ptr = static_cast<fp *>(dNodeData);
	const fp *input_ptr = static_cast<const fp *>(input);

	extern __shared__ __align__(alignof(double)) unsigned char shared[];
	fp *s_input = reinterpret_cast<fp *>(shared);
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int TM = blockDim.y;
	int TN = blockDim.x;
	int TK = 64;
	int tx = threadIdx.x;
	int ty = threadIdx.y;
	fp *s_weights = s_input + TM * TK;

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

		preact_ptr[off + i] = static_cast<fp>(value);
		dNodeData_ptr[off + i] = static_cast<fp>(isout ? value : activation(value, activation_type));
	}
}

template <typename fp>
bool launch_forward(noMlp &m, int curbatch, const void *inputs)
{
    for (int l = 0; l < m.layers_count; ++l)
    {
        const auto &layer = m.layers[l];
        const int previous = l == 0 ? 0 : m.layers[l - 1].nodedata_index;
        const bool isout = l == m.layers_count - 1;
        const dim3 block(32, 16);
        constexpr int tk = 64;
        const dim3 grid((layer.node_out + block.x - 1) / block.x,
                        (curbatch + block.y - 1) / block.y);
        const std::size_t smem_bytes = (block.y * tk + tk * block.x) * sizeof(fp);
        solvelayersbatch<fp><<<grid, block, smem_bytes>>>(
            layer.node_out, layer.node_in, layer.weight_index, layer.nodedata_index,
            layer.bias_index, previous, isout, m.d_weights, m.d_bias, m.d_preact,
            m.d_nodevals, m.nodedatabuffersize, m.activationInt, inputs, l == 0, curbatch);
        if (!geterror("launch batch layer", cudaGetLastError()))
            return false;
    }

    if (m.modeldata.output_mode == outputmode::softmaxCrossEntrophy)
        return applySoftmax<fp>(m, curbatch);
    return true;
}
