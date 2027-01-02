#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>
#include <type_traits>
#include "softmax.cuh"
#include "kernel/kernels.cuh"

template <typename d_f>
bool applySoftmax(noMlp &m, int curbatch)
{
    const int n = m.modeldata.node_out;
    const int threads = n>1024 ?1024: n>512 ? 512 : 256;
    const size_t smem = static_cast<size_t>(threads) * sizeof(ComputeType<d_f>);
    d_softmax<d_f><<<curbatch, threads, smem>>>(
        n,
        m.layers[m.layers_count - 1].nodedata_index,
        m.nodedatabuffersize,
        m.d_nodevals);
    return geterror("launch softmax", cudaGetLastError());
}
template bool applySoftmax<float>(noMlp &, int);
template bool applySoftmax<double>(noMlp &, int);
template bool applySoftmax<__half>(noMlp &, int);
template bool applySoftmax<__nv_bfloat16>(noMlp &, int);
