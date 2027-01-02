#include "kernels.cuh"

template <typename Index>
__global__ void convertr2c(
    void *indices, int n, int weight_index, int l_out, int lnin)
{
    Index *cw = static_cast<Index *>(indices);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    const int input = i % lnin;
    const int output = i / lnin;
    cw[weight_index + i] = weight_index + input * l_out + output;
}

template __global__ void convertr2c<int>(
    void *, int, int, int, int);
