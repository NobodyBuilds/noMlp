#include "noMlp.h"
#include "backpropbatched.h"
#include "train_batch.cuh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>

template <typename fp>
__global__ void getloss(int curBatch, const void *dNodeData, const void *dTarget,
						int d, int outputCount, int nodedatasize, bool issoftmax, void *loss_buffer)
{
	using Compute = ComputeType<fp>;
	auto &loss = *static_cast<Compute *>(loss_buffer);
	const fp *nodeData = static_cast<const fp *>(dNodeData);
	const fp *target = static_cast<const fp *>(dTarget);

	if (blockIdx.x != 0 || threadIdx.x != 0)
		return;

	for (int b = 0; b < curBatch; ++b)
	{
		int off = b * nodedatasize + d;
		int targetOff = b * outputCount;

		for (int i = 0; i < outputCount; ++i)
		{
			const auto p = static_cast<Compute>(nodeData[off + i]);
			const auto y = static_cast<Compute>(target[targetOff + i]);

			if (issoftmax)
			{
				loss += -y * std::log(std::fmax(p, Compute{1e-7}));
			}
			else
			{
				const auto diff = p - y;
				loss += Compute{0.5} * diff * diff;
			}
		}
	}
}

float noMlp::train_batch(std::vector<float> &inputs, std::vector<float> &targets)
{
    active_input_ptr = nullptr;
    inusebatchsize = 0;
    if (layers.empty() || modeldata.batchsize <= 1 || inputs.empty() ||
        inputs.size() % modeldata.node_in != 0)
    {
        printf("nomlp: train_batch needs an initialized model, batchsize greater than one, and complete inputs\n");
        return 0.0f;
    }

    const auto samples = inputs.size() / modeldata.node_in;
    if (samples > static_cast<std::size_t>((std::numeric_limits<int>::max)()) ||
        samples != targets.size() / modeldata.node_out || targets.size() % modeldata.node_out != 0)
        return 0.0f;

    if constexpr (nomlp_debug)
    {
        if (first_itr)
        {
            const auto finite = [](float value) { return std::isfinite(value); };
            if (!std::all_of(inputs.begin(), inputs.end(), finite) ||
                !std::all_of(targets.begin(), targets.end(), finite))
                return 0.0f;
        }
    }

    try
    {
        batchInputs.resize(static_cast<std::size_t>(modeldata.batchsize) * modeldata.node_in);
        batchTargets.resize(static_cast<std::size_t>(modeldata.batchsize) * modeldata.node_out);
        indices.resize(samples);
        std::iota(indices.begin(), indices.end(), 0);
        static thread_local std::mt19937 shuffleRng(1234);
        std::shuffle(indices.begin(), indices.end(), shuffleRng);

        return dispatch_precision(precision(), [&]<typename fp> {
            using Compute = ComputeType<fp>;
            using fp2 = typename FPTypes<fp>::type2;
            using fp4 = typename FPTypes<fp>::type4;
            if (!geterror("reset batch loss", cudaMemset(d_loss, 0, sizeof(Compute))))
                return 0.0f;

            const auto &output = layers.back();
            const bool softmax = modeldata.output_mode == outputmode::softmaxCrossEntrophy;
            const auto capacity = static_cast<std::size_t>(modeldata.batchsize);
            for (std::size_t start = 0; start < samples; start += capacity)
            {
                const int curbatch = static_cast<int>(std::min(capacity, samples - start));
                for (int b = 0; b < curbatch; ++b)
                {
                    const auto sample = static_cast<std::size_t>(indices[start + b]);
                    std::copy_n(inputs.data() + sample * modeldata.node_in, modeldata.node_in,
                                batchInputs.data() + static_cast<std::size_t>(b) * modeldata.node_in);
                    std::copy_n(targets.data() + sample * modeldata.node_out, modeldata.node_out,
                                batchTargets.data() + static_cast<std::size_t>(b) * modeldata.node_out);
                }
                if (!copy_from_host<fp>(d_inputs, batchInputs.data(),
                                        static_cast<std::size_t>(curbatch) * modeldata.node_in, "copy training inputs") ||
                    !copy_from_host<fp>(d_target, batchTargets.data(),
                                        static_cast<std::size_t>(curbatch) * modeldata.node_out, "copy training targets") ||
                    !launch_forward<fp>(*this, curbatch, d_inputs))
                    return 0.0f;

                getloss<fp><<<1, 1>>>(curbatch, d_nodevals, d_target, output.nodedata_index,
                                       output.node_out, nodedatabuffersize, softmax, d_loss);
                if (!geterror("launch batch loss", cudaGetLastError()) ||
                    !backpropogationbatch<fp, fp2, fp4>(curbatch, *this))
                    return 0.0f;
            }

            Compute loss = 0;
            if (!geterror("read batch loss", cudaMemcpy(&loss, d_loss, sizeof(loss), cudaMemcpyDeviceToHost)))
                return 0.0f;

            first_itr = false;
            return static_cast<float>(loss / static_cast<Compute>(samples));
        });
    }
    catch (const std::exception &error)
    {
        printf("nomlp: training failed: %s\n", error.what());
        return 0.0f;
    }
}
