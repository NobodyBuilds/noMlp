#include "kernels.cuh"
#include "../adam.h"

template <typename fp, typename fp2, typename fp4>
__global__ void step_buffer(
    int n, int bias_n, void *weights, void *bias, const void *__restrict__ weights_grad,
    const void *__restrict__ bias_grad, void *adam_weights, void *adam_bias, fp4 beta,
    ComputeType<fp> d_lr, int samples)
{
    fp *weight = static_cast<fp *>(weights);
    fp *bias_value = static_cast<fp *>(bias);
    const fp *weight_gradient = static_cast<const fp *>(weights_grad);
    const fp *bias_gradient = static_cast<const fp *>(bias_grad);
    fp2 *weight_moments = static_cast<fp2 *>(adam_weights);
    fp2 *bias_moments = static_cast<fp2 *>(adam_bias);

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    using Compute = ComputeType<fp>;
    const auto count = static_cast<Compute>(samples);
    adam_update(weight[i], weight_moments[i], static_cast<Compute>(weight_gradient[i]) / count, d_lr, beta);
    if (i < bias_n)
        adam_update(bias_value[i], bias_moments[i], static_cast<Compute>(bias_gradient[i]) / count, d_lr, beta);
}

template __global__ void step_buffer<float, float2, float4>(
    int, int, void *, void *, const void *__restrict__, const void *__restrict__, void *, void *,
    float4, ComputeType<float>, int);
template __global__ void step_buffer<double, double2, double4>(
    int, int, void *, void *, const void *__restrict__, const void *__restrict__, void *, void *,
    double4, ComputeType<double>, int);
template __global__ void step_buffer<__half, float2, float4>(
    int, int, void *, void *, const void *__restrict__, const void *__restrict__, void *, void *,
    float4, ComputeType<__half>, int);
template __global__ void step_buffer<__nv_bfloat16, float2, float4>(
    int, int, void *, void *, const void *__restrict__, const void *__restrict__, void *, void *,
    float4, ComputeType<__nv_bfloat16>, int);
