#include <cuda_runtime.h>
#include "noMlp.h"
#include "globals.h"

void noMlp::uploadCustomWeights(std::vector<float> &weights)
{
    if (weights.size() != weightbuffersize || d_weights == nullptr)
    {
        printf("nomlp: custom weights must match the initialized network\n");
        return;
    }

    if (dispatch_precision(precision(), [&]<typename fp> {
            return copy_from_host<fp>(d_weights, weights.data(), weights.size(), "upload custom weights");
        }))
        convert_weights_to_column_major(*this);
}

void noMlp::uploadCustomBiases(std::vector<float> &bias)
{
    if (bias.size() != biasbuffersize || d_bias == nullptr)
    {
        printf("nomlp: custom biases must match the initialized network\n");
        return;
    }

    dispatch_precision(precision(), [&]<typename fp> {
        return copy_from_host<fp>(d_bias, bias.data(), bias.size(), "upload custom biases");
    });
}

void noMlp::getWeights(std::vector<float> &container)
{
    container.resize(weightbuffersize);
    if (container.empty())
        return;
    dispatch_precision(precision(), [&]<typename fp> {
        return copy_to_host<fp>(container.data(), d_weights, container.size(), 1, container.size(), 0,
                                "read weights");
    });
}

void noMlp::getBias(std::vector<float> &container)
{
    container.resize(biasbuffersize);
    if (container.empty())
        return;
    dispatch_precision(precision(), [&]<typename fp> {
        return copy_to_host<fp>(container.data(), d_bias, container.size(), 1, container.size(), 0,
                                "read biases");
    });
}

template <typename Index>
__global__ void convertr2c(void *indices, int n, int weight_index, int l_out, int lnin)
{
    Index *cw = static_cast<Index *>(indices);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    const int input = i % lnin;
    const int output = i / lnin;
    cw[weight_index + i] = weight_index + input * l_out + output;
}

template <typename fp, typename Index>
__global__ void setcolumnweights(int n, const void *__restrict__ indices, void *buffer,
                                 const void *__restrict__ weights)
{
    const Index *column_indices = static_cast<const Index *>(indices);
    fp *column_weights = static_cast<fp *>(buffer);
    const fp *row_weights = static_cast<const fp *>(weights);

    int i =blockIdx.x*blockDim.x+threadIdx.x;
    if(i>= n)return;

    column_weights[i] = row_weights[column_indices[i]];

}


bool convert_weights_to_column_major(noMlp &m)
{
    if (!m.iscolumn_indices_initilized)
    {
        for (const auto &layer : m.layers)
        {
            const auto layer_weight_size = static_cast<std::size_t>(layer.node_in) * layer.node_out;
            convertr2c<int><<<(layer_weight_size + 255) / 256, 256>>>(
                m.colum_index, static_cast<int>(layer_weight_size), layer.weight_index,
                layer.node_out, layer.node_in);
            if (!geterror("launch weight transpose indices", cudaGetLastError()))
                return false;
        }
    }

    const int grid = blocks(m.weightbuffersize, 256);
    const bool success = dispatch_precision(m.precision(), [&]<typename fp> {
        setcolumnweights<fp, int><<<grid,256>>>(
            m.weightbuffersize, m.colum_index, m.column_major_weights, m.d_weights);
        return geterror("launch weight transpose", cudaGetLastError());
    });
    if (success)
        m.iscolumn_indices_initilized = true;
    return success;
}
