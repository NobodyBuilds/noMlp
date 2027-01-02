#include "kernels.cuh"
#include "../adam.h"

template <typename fp, typename fp2, typename fp4>
__global__ void proposed_tuneweights(
    int n, int nin, int l, int lw, int d, int l1d, const void *dDelta, const void *ddata,
    void *dWeights, const void *dNodeData, int nodedatasize, int curbatch, void *adam_weights,
    fp4 beta, ComputeType<fp> d_lr)
{

    const fp *dDelta_ptr = static_cast<const fp *>(dDelta);
    const fp *ddata_ptr = static_cast<const fp *>(ddata);
    fp *dWeights_ptr = static_cast<fp *>(dWeights);
    const fp *dNodeData_ptr = static_cast<const fp *>(dNodeData);
    fp2 *adam_weights_ptr = static_cast<fp2 *>(adam_weights);



    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || k >= nin)
        return;

    using Compute = ComputeType<fp>;
    Compute wgrad = 0;
    for (int b = 0; b < curbatch; ++b)
    {
        const int offset = b * nodedatasize;
        const fp nodeValue = (l == 0)
                                    ? ddata_ptr[b * nin + k]
                                    : dNodeData_ptr[offset + l1d + k];
        wgrad += static_cast<Compute>(dDelta_ptr[offset + d + i]) * static_cast<Compute>(nodeValue);
    }

    const int weightIndex = lw + k * n + i;
    adam_update(dWeights_ptr[weightIndex], adam_weights_ptr[weightIndex],
                wgrad / static_cast<Compute>(curbatch), d_lr, beta);
}

template __global__ void proposed_tuneweights<float, float2, float4>(
    int, int, int, int, int, int, const void *, const void *, void *, const void *, int, int,
    void *, float4, ComputeType<float>);
template __global__ void proposed_tuneweights<double, double2, double4>(
    int, int, int, int, int, int, const void *, const void *, void *, const void *, int, int,
    void *, double4, ComputeType<double>);
template __global__ void proposed_tuneweights<__half, float2, float4>(
    int, int, int, int, int, int, const void *, const void *, void *, const void *, int, int,
    void *, float4, ComputeType<__half>);
template __global__ void proposed_tuneweights<__nv_bfloat16, float2, float4>(
    int, int, int, int, int, int, const void *, const void *, void *, const void *, int, int,
    void *, float4, ComputeType<__nv_bfloat16>);
