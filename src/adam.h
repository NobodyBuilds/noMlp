#pragma once

#include "precision.h"
#include <cuda_runtime.h>
#include <cmath>
#include <type_traits>

inline float beta1 = 0.9f;
inline float beta2 = 0.999f;
inline bool initadam(noMlp &m)
{
    m.adam_step = 1;
    const std::size_t moment_size = dispatch_precision(m.precision(), [&]<typename fp> {
        return sizeof(typename FPTypes<fp>::type2);
    });
    const std::size_t weights_bytes = m.weightbuffersize * moment_size;
    const std::size_t bias_bytes = m.biasbuffersize * moment_size;
    return geterror("Adam weight allocation", cudaMalloc(&m.adam_weights, weights_bytes)) &&
           geterror("Adam bias allocation", cudaMalloc(&m.adam_bias, bias_bytes)) &&
           geterror("Adam weight initialization", cudaMemset(m.adam_weights, 0, weights_bytes)) &&
           geterror("Adam bias initialization", cudaMemset(m.adam_bias, 0, bias_bytes));
}

template <typename fp4>
fp4 adam_coefficients(int step)
{
    using Compute = decltype(fp4{}.x);
    const auto b1 = static_cast<Compute>(beta1);
    const auto b2 = static_cast<Compute>(beta2);
    const auto exponent = static_cast<Compute>(step);
    return {b1, b2, Compute{1} / (Compute{1} - std::pow(b1, exponent)),
                    Compute{1} / (Compute{1} - std::pow(b2, exponent))};
}

inline void clearadam(noMlp &m)
{
    if (m.adam_weights != nullptr)
    {
        const cudaError_t err = cudaFree(m.adam_weights);
        geterror("cudaFree Adam weights", err);
        if (err == cudaSuccess)
            m.adam_weights = nullptr;
    }
    if (m.adam_bias != nullptr)
    {
        const cudaError_t err = cudaFree(m.adam_bias);
        geterror("cudaFree Adam bias", err);
        if (err == cudaSuccess)
            m.adam_bias = nullptr;
    }
    m.adam_step = 1;
}
template <typename fp, typename fp2, typename fp4>
inline __host__ __device__ void adam_update(fp &w, fp2 &mv, ComputeType<fp> gradient,
                                          ComputeType<fp> lrate, fp4 beta)
{
    using Compute = ComputeType<fp>;
    const Compute b1 = static_cast<Compute>(beta.x);
    const Compute b2 = static_cast<Compute>(beta.y);
    const Compute bt1 = static_cast<Compute>(beta.z);
    const Compute bt2 = static_cast<Compute>(beta.w);
    const Compute g = static_cast<Compute>(gradient);
    const Compute m = b1 * static_cast<Compute>(mv.x) + (Compute{1} - b1) * g;
    const Compute v = b2 * static_cast<Compute>(mv.y) + (Compute{1} - b2) * g * g;
    mv.x = static_cast<decltype(mv.x)>(m);
    mv.y = static_cast<decltype(mv.y)>(v);
    w = static_cast<fp>(static_cast<Compute>(w) -
                        static_cast<Compute>(lrate) * (m * bt1) / (std::sqrt(v * bt2) + Compute{1e-6}));
}
