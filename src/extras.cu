#include <cuda_runtime.h>
#include "noMlp.h"
#include "backpropkernels.cuh"
#include "globals.h"


void noMlp::uploadCustomWeights(std::vector<float> &weights)
{

    if (weights.size() != weightbuffersize)
    {
        printf("custom weights does not match current network structre \n");
        return;
    }

    if (!geterror("uploading custom weights", cudaMemcpy(d_weights, weights.data(), weightbuffersize * sizeof(float), cudaMemcpyHostToDevice)))
    {
        return;
    }
    convert_weights_to_column_major(*this);
}
void noMlp::uploadCustomBiases(std::vector<float> &bias)
{

    if (bias.size() != biasbuffersize)
    {
        printf("custom bias does not match current network structre \n");
        return;
    }

    if (!geterror("uploading custom bias", cudaMemcpy(d_bias, bias.data(), biasbuffersize * sizeof(float), cudaMemcpyHostToDevice)))
    {
        return;
    }
}

void noMlp::getWeights(std::vector<float>& constainer){
    constainer.resize(weightbuffersize);
    if (!geterror("getting weights copy", cudaMemcpy(constainer.data(), d_weights, weightbuffersize * sizeof(float), cudaMemcpyDeviceToHost)))
    {
        return;
    }

}
void noMlp::getBias(std::vector<float>& constainer){
    constainer.resize(biasbuffersize);
    if (!geterror("getting bias copy", cudaMemcpy(constainer.data(), d_bias, biasbuffersize * sizeof(float), cudaMemcpyDeviceToHost)))
    {
        return;
    }

}


__global__ void convertr2c( int *cw, int n, int weight_index, int l_out, int lnin)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    const int input = i % lnin;
    const int output = i / lnin;
    cw[weight_index + i] = weight_index + input * l_out + output;
}

__global__ void setcolumnweights(int n,const int* __restrict__ indices, float* buffer ,const float* __restrict__ weights){

    int i =blockIdx.x*blockDim.x+threadIdx.x;
    if(i>= n)return;

    buffer[i] = weights[indices[i]];

}


void convert_weights_to_column_major(noMlp &m)
{   
    if(!m.iscolumn_indices_initilized){
    for (int layer = 0; layer < m.layers_count; ++layer)
    {
        const layerstruct &weights = m.layers[layer];
        const int l_out = weights.node_out;
        const int lnin = weights.node_in;
        const int weight_index = weights.weight_index;
        const size_t layer_weight_size = static_cast<size_t>(lnin) * l_out;

        convertr2c<<<(layer_weight_size + 255) / 256, 256>>>(
           m.colum_index, static_cast<int>(layer_weight_size),
            weight_index, l_out, lnin);
    }
    int grid =blocks(m.weightbuffersize,256);

        setcolumnweights<<<grid,256>>>(m.weightbuffersize,m.colum_index,m.column_major_weights,m.d_weights);
        if(!checkkernel("weights tranpose to column major")) return ;
     

    m.iscolumn_indices_initilized=true;
}
    else{
        int grid =blocks(m.weightbuffersize,256);

        setcolumnweights<<<grid,256>>>(m.weightbuffersize,m.colum_index,m.column_major_weights,m.d_weights);
        if(!checkkernel("weights tranpose to column major")) return ;
    }
}