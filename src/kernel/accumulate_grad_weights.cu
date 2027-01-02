#include "kernels.cuh"

template <typename fp>
__global__ void acumulate_grad_weights(
    int n, int nin, int l, int lw, int d, int l1d, const void *dDelta, const void *ddata,
    const void *dNodeData, int nodedatasize, int curbatch, void *weights_grad)
{

    const fp *dDelta_ptr = static_cast<const fp *>(dDelta);
    const fp *ddata_ptr = static_cast<const fp *>(ddata);
    const fp *dNodeData_ptr = static_cast<const fp *>(dNodeData);
    fp* weights_grad_ptr = static_cast<fp *>(weights_grad);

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
    weights_grad_ptr[weightIndex] = static_cast<fp>(static_cast<Compute>(weights_grad_ptr[weightIndex]) + wgrad);
}

template __global__ void acumulate_grad_weights<float>(
    int, int, int, int, int, int, const void *, const void *, const void *, int, int, void *);
template __global__ void acumulate_grad_weights<double>(
    int, int, int, int, int, int, const void *, const void *, const void *, int, int, void *);
template __global__ void acumulate_grad_weights<__half>(
    int, int, int, int, int, int, const void *, const void *, const void *, int, int, void *);
template __global__ void acumulate_grad_weights<__nv_bfloat16>(
    int, int, int, int, int, int, const void *, const void *, const void *, int, int, void *);
