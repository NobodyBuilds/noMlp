#include <cuda_runtime.h>
#include "backpropkernels.cuh"
#include "adam.h"
#include "noMlp.h"

__global__ void step_buffer(int n,
                            float *buffer,
                            const float *__restrict__ grad, float2 *adam_buffer, const float4 beta, const float d_lr, int samples)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    adam_update(buffer[i], adam_buffer[i], grad[i] / samples, d_lr, beta);
}

void noMlp::step()
{
    if(accumulated_samples==0){
        printf("Warning: No accumulated samples for step,run backward pass first to accumulate gradients\n");
        return;}
    float betat2 = 1.0f / (1.0f - powf(beta2, adam_step));
    float betat1 = 1.0f / (1.0f - powf(beta1, adam_step));
    const float4 beta = {beta1, beta2, betat1, betat2};

    int threads = 1024;
    int blocks = (weightbuffersize + threads - 1) / threads;
    step_buffer<<<blocks, threads>>>(weightbuffersize, d_weights, weights_grad, adam_weights, beta, modeldata.lr, accumulated_samples);
    blocks = (biasbuffersize + threads - 1) / threads;
    step_buffer<<<blocks, threads>>>(biasbuffersize, d_bias, bias_grad, adam_bias, beta, modeldata.lr, accumulated_samples);

    convert_weights_to_column_major(*this);
    adam_step++;
}

void noMlp::zero_grad()
{
    cudaMemset(weights_grad, 0, weightbuffersize * sizeof(float));
    cudaMemset(bias_grad, 0, biasbuffersize * sizeof(float));
    accumulated_samples = 0;
}
