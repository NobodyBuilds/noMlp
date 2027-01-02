#include <cuda_runtime.h>
#include "adam.h"
#include "noMlp.h"
#include "globals.h"
#include "kernel/kernels.cuh"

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
