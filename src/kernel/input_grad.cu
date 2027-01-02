#include "kernels.cuh"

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

template __global__ void input_grads<float>(
    int, int, int, const void *__restrict__, const void *__restrict__, void *__restrict__);
template __global__ void input_grads<double>(
    int, int, int, const void *__restrict__, const void *__restrict__, void *__restrict__);
template __global__ void input_grads<__half>(
    int, int, int, const void *__restrict__, const void *__restrict__, void *__restrict__);
template __global__ void input_grads<__nv_bfloat16>(
    int, int, int, const void *__restrict__, const void *__restrict__, void *__restrict__);
