#include "kernels.cuh"

template <typename fp, typename Index>
__global__ void setcolumnweights(
    int n, const void *__restrict__ indices, void *buffer, const void *__restrict__ weights)
{
    const Index *column_indices = static_cast<const Index *>(indices);
    fp *column_weights = static_cast<fp *>(buffer);
    const fp *row_weights = static_cast<const fp *>(weights);

    int i =blockIdx.x*blockDim.x+threadIdx.x;
    if(i>= n)return;

    column_weights[i] = row_weights[column_indices[i]];

}

template __global__ void setcolumnweights<float, int>(
    int, const void *__restrict__, void *, const void *__restrict__);
template __global__ void setcolumnweights<double, int>(
    int, const void *__restrict__, void *, const void *__restrict__);
template __global__ void setcolumnweights<__half, int>(
    int, const void *__restrict__, void *, const void *__restrict__);
template __global__ void setcolumnweights<__nv_bfloat16, int>(
    int, const void *__restrict__, void *, const void *__restrict__);
