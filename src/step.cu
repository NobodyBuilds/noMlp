#include <cuda_runtime.h>
#include "adam.h"
#include "noMlp.h"
#include "globals.h"

template <typename fp, typename fp2, typename fp4>
__global__ void step_buffer(int n, int bias_n, void *weights, void *bias,
                            const void *__restrict__ weights_grad, const void *__restrict__ bias_grad,
                            void *adam_weights, void *adam_bias, fp4 beta, ComputeType<fp> d_lr, int samples)
{
    fp *weight = static_cast<fp *>(weights);
    fp *bias_value = static_cast<fp *>(bias);
    const fp *weight_gradient = static_cast<const fp *>(weights_grad);
    const fp *bias_gradient = static_cast<const fp *>(bias_grad);
    fp2 *weight_moments = static_cast<fp2 *>(adam_weights);
    fp2 *bias_moments = static_cast<fp2 *>(adam_bias);

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    using Compute = ComputeType<fp>;
    const auto count = static_cast<Compute>(samples);
    adam_update(weight[i], weight_moments[i], static_cast<Compute>(weight_gradient[i]) / count, d_lr, beta);
    if (i < bias_n)
        adam_update(bias_value[i], bias_moments[i], static_cast<Compute>(bias_gradient[i]) / count, d_lr, beta);
}

void noMlp::step()
{
    if (accumulated_samples == 0)
    {
        printf("nomlp: run backward before step to accumulate gradients\n");
        return;
    }

    const int threads = 1024;
    const int blocks = (weightbuffersize + threads - 1) / threads;
    const bool success = dispatch_precision(precision(), [&]<typename fp> {
        using fp2 = typename FPTypes<fp>::type2;
        using fp4 = typename FPTypes<fp>::type4;
        step_buffer<fp, fp2, fp4><<<blocks, threads>>>(
            weightbuffersize, biasbuffersize, d_weights, d_bias, weights_grad, bias_grad,
            adam_weights, adam_bias, adam_coefficients<fp4>(adam_step),
            static_cast<ComputeType<fp>>(modeldata.lr), accumulated_samples);
        return geterror("launch optimizer step", cudaGetLastError());
    });
    if (success)
    {
        ++adam_step;
        convert_weights_to_column_major(*this);
    }
}

void noMlp::zero_grad()
{
    const auto element_size = sizeoffp(precision());
    if (weights_grad != nullptr)
        geterror("zero weight gradients", cudaMemset(weights_grad, 0, weightbuffersize * element_size));
    if (bias_grad != nullptr)
        geterror("zero bias gradients", cudaMemset(bias_grad, 0, biasbuffersize * element_size));
    accumulated_samples = 0;
}
