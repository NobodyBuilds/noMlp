#include "kernels.cuh"
#include <cmath>

template <typename fp>
__global__ void getloss(
    int curBatch, const void *dNodeData, const void *dTarget, int d, int outputCount,
    int nodedatasize, bool issoftmax, void *loss_buffer)
{
	using Compute = ComputeType<fp>;
	auto &loss = *static_cast<Compute *>(loss_buffer);
	const fp *nodeData = static_cast<const fp *>(dNodeData);
	const fp *target = static_cast<const fp *>(dTarget);

	if (blockIdx.x != 0 || threadIdx.x != 0)
		return;

	for (int b = 0; b < curBatch; ++b)
	{
		int off = b * nodedatasize + d;
		int targetOff = b * outputCount;

		for (int i = 0; i < outputCount; ++i)
		{
			const auto p = static_cast<Compute>(nodeData[off + i]);
			const auto y = static_cast<Compute>(target[targetOff + i]);

			if (issoftmax)
			{
				loss += -y * std::log(std::fmax(p, Compute{1e-7}));
			}
			else
			{
				const auto diff = p - y;
				loss += Compute{0.5} * diff * diff;
			}
		}
	}
}

template __global__ void getloss<float>(
    int, const void *, const void *, int, int, int, bool, void *);
template __global__ void getloss<double>(
    int, const void *, const void *, int, int, int, bool, void *);
template __global__ void getloss<__half>(
    int, const void *, const void *, int, int, int, bool, void *);
template __global__ void getloss<__nv_bfloat16>(
    int, const void *, const void *, int, int, int, bool, void *);
