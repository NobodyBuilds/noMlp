#include "kernels.cuh"
#include "../activations.h"

template <typename fp>
__global__ void compute_delta(
    int n, int d, int l1_nout, int l1w, int l1_nin, int l1d, bool outlayer,
    const void *__restrict__ nodedata, void *dDelta, const void *__restrict__ dWeights,
    const void *__restrict__ dtarget, const void *__restrict__ dpreact, int nodedatasize,
    int activation_type, bool external_grad, bool softmax, int curbatch)
{

    const fp* nodedata_ptr = static_cast<const fp*>(nodedata);
    const fp* dWeights_ptr = static_cast<const fp*>(dWeights);
    fp* dDelta_ptr = static_cast<fp*>(dDelta);
    const fp* dtarget_ptr = static_cast<const fp*>(dtarget);
    const fp* dpreact_ptr = static_cast<const fp*>(dpreact);

    using Compute = ComputeType<fp>;
    extern __shared__ __align__(alignof(double)) unsigned char shared[];
    fp *s_input = reinterpret_cast<fp *>(shared);

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    int tm = blockDim.y;
    int tn = blockDim.x;
    constexpr int tk = 64;
    fp *s_weight = s_input + tm * tk;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    if (!outlayer)
    {

        Compute value = 0;
        for (int start = 0; start < l1_nout; start += tk)
        {

            int idx = start  + tx;
            if (idx < l1_nout && j < curbatch)
            {
                s_input[ty * tk + tx] = dDelta_ptr[j * nodedatasize + l1d +idx];
            }
            else
            {
                s_input[ty * tk + tx] = 0.0f;
            }

            for (int r = ty; r < tk; r += tm)
            {
                int widx = start + r;
                if (widx < l1_nout && i < n)
                {
                    s_weight[r * tn + tx] = dWeights_ptr[l1w + widx * l1_nin + i];
                }
                else
                {
                    s_weight[r * tn + tx] = 0.0f;
                }
            }
            __syncthreads();

            for (int k = 0; k < tk; k++)
            {
                value += static_cast<Compute>(s_input[ty * tk + k]) *
                         static_cast<Compute>(s_weight[k * tn + tx]);
            }
            __syncthreads();
        }
        if (i < n && j < curbatch)
        {

            int off = j * nodedatasize + d + i;
            dDelta_ptr[off] = static_cast<fp>(value * dslope(static_cast<Compute>(dpreact_ptr[off]), activation_type));
        }
    }
    else
    {
        if (i >= n||j>=curbatch)
            return;

        const int outputOffset = j * nodedatasize + d;
        const int targetOffset = j * n;
        if (external_grad && softmax)
        {
            Compute dot = 0;
            for (int k = 0; k < n; k++)
            {
                dot += static_cast<Compute>(nodedata_ptr[outputOffset + k]) *
                       static_cast<Compute>(dtarget_ptr[targetOffset + k]);

            }
            const auto p = static_cast<Compute>(nodedata_ptr[outputOffset + i]);
            const auto g = static_cast<Compute>(dtarget_ptr[targetOffset + i]);
            dDelta_ptr[outputOffset + i] = static_cast<fp>(p * (g - dot));
        }
        else if (external_grad)
        {
            dDelta_ptr[outputOffset + i] = dtarget_ptr[targetOffset + i];
        }
        else
        {
            dDelta_ptr[outputOffset + i] =
                static_cast<fp>(static_cast<Compute>(nodedata_ptr[outputOffset + i]) -
                                static_cast<Compute>(dtarget_ptr[targetOffset + i]));
        }
    }
}

template __global__ void compute_delta<float>(
    int, int, int, int, int, int, bool, const void *__restrict__, void *, const void *__restrict__,
    const void *__restrict__, const void *__restrict__, int, int, bool, bool, int);
template __global__ void compute_delta<double>(
    int, int, int, int, int, int, bool, const void *__restrict__, void *, const void *__restrict__,
    const void *__restrict__, const void *__restrict__, int, int, bool, bool, int);
template __global__ void compute_delta<__half>(
    int, int, int, int, int, int, bool, const void *__restrict__, void *, const void *__restrict__,
    const void *__restrict__, const void *__restrict__, int, int, bool, bool, int);
template __global__ void compute_delta<__nv_bfloat16>(
    int, int, int, int, int, int, bool, const void *__restrict__, void *, const void *__restrict__,
    const void *__restrict__, const void *__restrict__, int, int, bool, bool, int);
