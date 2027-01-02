#pragma once

#include <vector>
#include <string_view>
#include <cstdio>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define nomlp_debug false

inline bool geterror(const char *label, cudaError_t err)
{

    if (err != cudaSuccess)
    {
        if constexpr (nomlp_debug)
            std::printf("nomlp: %s failed: %s\n", label, cudaGetErrorString(err));
        else
            std::printf("nomlp: CUDA error: %s\n", cudaGetErrorString(err));
        return false;
    }
    return true;
}

inline bool checkkernel(const char *label)
{
    if constexpr (nomlp_debug)
        return geterror(label, cudaGetLastError());
    return true;
}

inline bool checkkernels(const char *label)
{
    if constexpr (nomlp_debug)
        return true;
    return geterror(label, cudaGetLastError());
}
struct layerstruct
{
    int node_in;
    int node_out;
    int weight_index;
    int bias_index;
    int nodedata_index;
};
enum class outputmode
{
    linearMse,
    softmaxCrossEntrophy
};
enum class activationType
{
    tanh,
    relu,
    leakyRelu,
    silu
};

enum class floatType
{
    FP64, // double
    FP32, // float
    FP16, //__half
    BF16  //__nv_bfloat16
};

struct modelconfig
{
    int node_in = 0;
    int node_out = 0;
    int batchsize = 1;
    float lr = 0.0f;

    const char *checkpoint_adrs = nullptr;

    outputmode output_mode = outputmode::linearMse;
    activationType activation = activationType::tanh;
    floatType float_precision = floatType::FP32; // Applied by init().

    std::vector<int> network;
};

class noMlp
{
private:
    floatType precision_ = floatType::FP32;
    float *device_api_input_grad_ = nullptr;

public:
    std::vector<layerstruct> layers;
    std::vector<float> host_outputs;
    std::vector<float> host_weights_array;
    std::vector<float> host_bias_array;
    std::vector<int> indices;
    std::vector<float> batchInputs;
    std::vector<float> batchTargets;
    int layers_count = 0;

    // Inputs and targets
    void *d_inputs = nullptr;
    void *d_target = nullptr;

    // Parameters
    void *d_weights = nullptr;
    void *column_major_weights = nullptr;
    void *d_bias = nullptr;

    // Activations
    void *d_nodevals = nullptr;
    void *d_preact = nullptr;
    void *d_outputs = nullptr; // Float output buffer for forward_device().
    void *d_loss = nullptr;

    // Gradients
    void *d_inputs_grad = nullptr;
    void *d_delta = nullptr;
    void *weights_grad = nullptr;
    void *bias_grad = nullptr;

    // Optimizer states
    void *adam_weights = nullptr; // x = m, y = v
    void *adam_bias = nullptr;    // x = m, y = v

    bool iscolumn_indices_initilized = false;
    void *colum_index = nullptr;
    bool first_itr = true;
    int adam_step = 1;
    int accumulated_samples = 0;
    int weightbuffersize = 0;
    int biasbuffersize = 0;
    int nodedatabuffersize = 0;
    int activationInt = 1;
    int inusebatchsize = 0;

    const void *active_input_ptr = nullptr;

    modelconfig modeldata;

    void init(modelconfig &model);

    floatType precision() const noexcept { return precision_; }

    void close();

    float train_batch(std::vector<float> &inputs, std::vector<float> &targets);

    std::vector<float> inference_batch(std::vector<float> &inputs);

    bool save_checkpoint();
    bool load_checkpoint();

    void update_checkpoint_address(const char *path)
    {
        modeldata.checkpoint_adrs = path;
    }
    void update_learning_rate(float lr)
    {
        modeldata.lr = lr;
    }

    std::vector<float> forward(
        const std::vector<float> &inputs, int batchsize = -1);

    std::vector<float> backward(
        const std::vector<float> &targets,
        int batchsize = -1,
        bool external_gradient = false);

    void step();
    void zero_grad();

    void uploadCustomWeights(std::vector<float> &weights);
    void uploadCustomBiases(std::vector<float> &bias);
    void getWeights(std::vector<float> &constainer);
    void getBias(std::vector<float> &constainer);

    // Device API inputs and results are float in every model precision.
    float *forward_device(float *inputs, int batchsize = -1);

    float *backward_device(float *targets, int batchsize, bool external_gradient = false);

    noMlp() = default;

    ~noMlp()
    {
        close();
    }

    noMlp(const noMlp &) = delete;
    noMlp &operator=(const noMlp &) = delete;
};
