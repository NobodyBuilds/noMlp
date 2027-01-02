#pragma once

#include "noMlp.h"
#include <stdexcept>
#include <type_traits>
#include <vector>

template <typename fp>
using ComputeType = std::conditional_t<std::is_same_v<fp, double>, double, float>;

template <typename fp>
struct FPTypes
{
    using type2 = float2;
    using type4 = float4;
};

template <>
struct FPTypes<double>
{
    using type2 = double2;
    using type4 = double4;
};

template <typename Function>
decltype(auto) dispatch_precision(floatType precision, Function &&function)
{
    switch (precision)
    {
    case floatType::FP64:
        return function.template operator()<double>();
    case floatType::FP32:
        return function.template operator()<float>();
    case floatType::FP16:
        return function.template operator()<__half>();
    case floatType::BF16:
        return function.template operator()<__nv_bfloat16>();
    }
    throw std::invalid_argument("nomlp: invalid model precision");
}

inline std::size_t sizeoffp(floatType precision)
{
    switch (precision)
    {
    case floatType::FP64: return sizeof(double);
    case floatType::FP32: return sizeof(float);
    case floatType::FP16: return sizeof(__half);
    case floatType::BF16: return sizeof(__nv_bfloat16);
    }
    return 0;
}

template <typename fp>
bool copy_from_host(void *device, const float *host, std::size_t count, const char *label)
{
    if constexpr (std::is_same_v<fp, float>)
    {
        return geterror(label, cudaMemcpy(device, host, count * sizeof(float), cudaMemcpyHostToDevice));
    }
    else
    {
        std::vector<fp> converted(host, host + count);
        return geterror(label, cudaMemcpy(device, converted.data(), count * sizeof(fp), cudaMemcpyHostToDevice));
    }
}

template <typename fp>
bool copy_to_host(float *host, const void *device, std::size_t cols, std::size_t rows,
                  std::size_t stride, std::size_t offset, const char *label)
{
    const fp *source = static_cast<const fp *>(device) + offset;
    if constexpr (std::is_same_v<fp, float>)
    {
        return geterror(label, cudaMemcpy2D(host, cols * sizeof(float), source,
                                            stride * sizeof(float), cols * sizeof(float),
                                            rows, cudaMemcpyDeviceToHost));
    }
    else
    {
        std::vector<fp> converted(cols * rows);
        if (!geterror(label, cudaMemcpy2D(converted.data(), cols * sizeof(fp), source,
                                          stride * sizeof(fp), cols * sizeof(fp),
                                          rows, cudaMemcpyDeviceToHost)))
            return false;
        for (std::size_t i = 0; i < converted.size(); ++i)
            host[i] = static_cast<float>(converted[i]);
        return true;
    }
}
