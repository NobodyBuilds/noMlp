#include <cuda_runtime.h>
#include "adam.h"
#include "noMlp.h"
#include "globals.h"

__global__ void step_buffer(int n,int bias_n,
                            float *buffer,float* buffer2,
                            const float *__restrict__ grad,const float* __restrict__ grad2, float2 *adam_buffer ,float2* adam_buffer2, const float4 beta, const float d_lr, int samples)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    adam_update(buffer[i], adam_buffer[i], grad[i] / samples, d_lr, beta);//weights
    if(i<bias_n){
        //since weights size will alway be more then bias we can do this .it may be wrong

    adam_update(buffer2[i], adam_buffer2[i], grad2[i] / samples, d_lr, beta);//bias

    }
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
    step_buffer<<<blocks, threads>>>(weightbuffersize,biasbuffersize ,d_weights,d_bias, weights_grad, bias_grad, adam_weights,adam_bias, beta, modeldata.lr, accumulated_samples);
   
    convert_weights_to_column_major(*this);
    adam_step++;
}

void noMlp::zero_grad()
{
    cudaMemset(weights_grad, 0, weightbuffersize * sizeof(float));
    cudaMemset(bias_grad, 0, biasbuffersize * sizeof(float));
    accumulated_samples = 0;
}
