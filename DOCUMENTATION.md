# noMlp documentation

See the [README](README.md) for setup and a complete program. The public interface is in [include/noMlp.h](include/noMlp.h).

| I want to… | Use |
| --- | --- |
| Train on a dataset with automatic updates | [`train_batch()`](#batched-training) |
| Predict without training | [`inference_batch()`](#inference) |
| Control individual training steps | [`forward()` and `backward()`](#single-sample-training) |
| Supply a custom loss | [External gradients](#external-gradients) |
| Combine several batches into one update | [Gradient accumulation](#gradient-accumulation) |
| Keep data on the GPU | [Device API](#device-api) |
| Set or inspect parameters | [Custom weights and biases](#custom-weights-and-biases) |
| Save or resume training | [Checkpoints](#checkpoints) |
| Look up a signature or diagnose a problem | [API reference](#public-api-reference) · [Troubleshooting](#common-mistakes-and-troubleshooting) |

## Model configuration

The examples below use this setup inside `main()`. Include `"noMlp.h"`, `<vector>`, and `<cstdio>`. Run each example separately with the initialized model unless it specifies another setup.

```cpp
modelconfig config;
config.node_in = 2;
config.node_out = 1;
config.network = {2, 8, 4, 1};
config.batchsize = 4;
config.lr = 0.01f;
config.activation = activationType::tanh;
config.output_mode = outputmode::linearMse;

noMlp model;
model.init(config);
if (model.layers.empty())
    return 1;
```

`init()` copies the configuration, builds the layers, initializes parameters, and allocates CUDA buffers and Adam state. It returns `void`. Check for an empty `layers` vector before using the model and read any printed errors.

| `modelconfig` field | Default | Meaning |
| --- | --- | --- |
| `int node_in` | `0` | Features per sample. Must equal `network.front()`. |
| `int node_out` | `0` | Outputs per sample. Must equal `network.back()`. |
| `std::vector<int> network` | Empty | Width of each layer, including both endpoints. |
| `int batchsize` | `1` | Maximum samples per forward pass. Must be positive. |
| `float lr` | `0.0f` | Adam learning rate. Set a positive value for training. |
| `activationType activation` | `activationType::tanh` | One activation shared by all hidden layers. |
| `outputmode output_mode` | `outputmode::linearMse` | Output transformation and built-in loss. |
| `const char *checkpoint_adrs` | `nullptr` | Borrowed directory path for saving and loading. |

### Network architecture

List at least two positive widths in input-to-output order. Each adjacent pair defines one fully connected layer with a bias for each output.

- `{2, 1}` connects two inputs directly to one output.
- `{2, 8, 4, 1}` has two hidden layers of widths 8 and 4.
- `{2, 8, 3}` has three outputs. Set `node_out = 3` as well.

Changing the original `config` after initialization does not reconfigure the model. Calling `init()` again discards the previous model, even if the new dimensions fail validation.

### Activation functions

| Hidden activation | What it does |
| --- | --- |
| `activationType::tanh` | Squashes values into the range −1 to 1. |
| `activationType::relu` | Sets negative values to zero. |
| `activationType::leakyRelu` | Multiplies negative values by 0.01. |
| `activationType::silu` | Computes `x * sigmoid(x)`. |

### Output modes

- `outputmode::linearMse` returns raw values. Use numeric targets for regression. The loss per sample is half the sum of squared errors across outputs.
- `outputmode::softmaxCrossEntrophy` returns class probabilities. Use one target value per class, with each row summing to one. The loss per sample is cross-entropy. The spelling `Entrophy` matches the header.

For a three-class problem, set these fields **before** calling `init()`. Here the first sample belongs to class 0 and the second to class 2.

```cpp
config.node_out = 3;
config.network = {2, 8, 3};
config.output_mode = outputmode::softmaxCrossEntrophy;
std::vector<float> classTargets{1, 0, 0,  0, 0, 1};
```

## Input dimensions and batch sizes

Store samples consecutively in a flat array of `float`. For example, `{1, 2, 3, 4}` represents two samples `(1, 2)` and `(3, 4)` when `node_in == 2`. The device API uses the same layout. Counts below are in floats.

| Buffer for B samples | Required count |
| --- | --- |
| Inputs or returned input gradients | `B * node_in` |
| Predictions, targets, or external gradients | `B * node_out` |

- **Manual passes** accept `1 <= B <= config.batchsize`. Pass the same B to forward and backward. The sentinel `-1` selects the configured capacity, even if the previous call used a smaller batch. `backward_device()` requires an explicit batch argument.
- **Dataset calls** take any positive number of complete samples and split them into batches, including a shorter final batch. `train_batch()` requires a configured capacity greater than one. `inference_batch()` also works with capacity one.
- Pass finite values and validate sizes before calling. Device pointers carry no size information. Keep dimensions and index products within the implementation's `int` range and available GPU memory.

## Single-sample training

Use an explicit batch size of one when the model has room for more samples.

```cpp
std::vector<float> input{0.25f, 0.75f};
std::vector<float> target{1.0f};

model.zero_grad();
auto output = model.forward(input, 1);
if (output.empty())
    return 1;

auto inputGrad = model.backward(target, 1);
if (inputGrad.empty())
    return 1;

model.step();
model.zero_grad();
```

### Forward and backward propagation

`forward()` copies inputs to the GPU, computes predictions, and saves intermediate values for backpropagation. The returned host vector contains the predictions **before** any update.

`backward()` uses those saved values and the targets to accumulate weight and bias gradients. It returns the gradient of the loss with respect to each input. For the example above, the prediction has one value and the input gradient has two.

Pair each backward pass with a fresh forward pass. Another forward replaces the saved values. Both dataset calls invalidate a pending forward pass. Finish backward before changing parameters or loading a checkpoint.

## Batched training

Pass the whole dataset to `train_batch()`. These six pairs form two mini-batches of four and two with the example configuration.

```cpp
std::vector<float> inputs{
    0, 0,  0, 1,  1, 0,  1, 1,  2, 0,  0, 2
};
std::vector<float> targets{0, 1, 1, 2, 2, 2};

float loss = model.train_batch(inputs, targets);
std::printf("Average loss: %f\n", loss);
```

Each call shuffles the sample indices, processes each sample once, and applies Adam after each mini-batch. The returned loss is the sum of the per-sample losses evaluated during that pass divided by the number of samples. An error can also return `0.0f`.

No separate `step()` is needed. Finish or clear pending manual gradients before switching to `train_batch()`, which updates parameters independently of those buffers.

For one batch in a specific order, use the manual API.

```cpp
std::vector<float> inputs{0, 0,  0, 1,  1, 0,  1, 1};
std::vector<float> targets{0, 1, 1, 2};

model.zero_grad();
auto predictions = model.forward(inputs, 4);
if (predictions.empty() || model.backward(targets, 4).empty())
    return 1;
model.step();
model.zero_grad();
```

## Inference

`inference_batch()` returns predictions in input order without updating parameters. Use `forward()` instead if you need to backpropagate later.

```cpp
std::vector<float> inputs{0, 1,  1, 1};
auto predictions = model.inference_batch(inputs);
if (predictions.size() != 2)
    return 1;

std::printf("First: %f, second: %f\n", predictions[0], predictions[1]);
```

Check that the input is nonempty and evenly divisible by `node_in`. The implementation uses integer division when counting samples. It can ignore a partial final row or return stale output if there is no complete row.

## External gradients

Set `external_gradient = true` to pass the derivative of your loss with respect to the forward output. For example, the derivative of absolute error is +1 above the target and −1 below it. Here we choose zero at equality.

```cpp
std::vector<float> input{0.25f, 0.75f};
model.zero_grad();
auto output = model.forward(input, 1);
if (output.empty())
    return 1;

float error = output[0] - 1.0f;
std::vector<float> grad{error > 0 ? 1.0f : (error < 0 ? -1.0f : 0.0f)};
auto inputGrad = model.backward(grad, 1, true);
if (inputGrad.empty())
    return 1;
model.step();
model.zero_grad();
```

For linear outputs, the supplied gradient goes directly into the output layer. For softmax, supply gradients with respect to **probabilities**. noMlp applies the softmax derivative internally. Passing gradients already computed with respect to logits would apply that derivative twice.

## Gradient accumulation

Each successful manual backward pass adds parameter gradients and increases `accumulated_samples` by its batch size. Here one Adam update covers three samples.

```cpp
std::vector<float> first{0, 1,  1, 0};
std::vector<float> firstTargets{1, 1};
std::vector<float> last{1, 1};
std::vector<float> lastTarget{2};

model.zero_grad();
if (model.forward(first, 2).empty() || model.backward(firstTargets, 2).empty())
    return 1;
if (model.forward(last, 1).empty() || model.backward(lastTarget, 1).empty())
    return 1;
model.step();
model.zero_grad();
```

- `step()` divides the accumulated parameter gradients by the total sample count, applies Adam, and advances the optimizer step. Supply per-sample external gradients to avoid averaging twice. With no accumulated samples, it prints a warning and returns.
- `step()` leaves the gradients and count in place. Calling it twice reuses them.
- `zero_grad()` clears the weight and bias gradients and the count. It preserves parameters and Adam history. Call it after the update or before the next accumulation cycle.

### Learning rate

```cpp
model.update_learning_rate(0.001f);
```

This sets the rate for subsequent Adam updates in either training path. It preserves the optimizer history. The default rate of zero leaves parameters unchanged.

## Device API

Use `forward_device()` and `backward_device()` when your data already lives on the GPU. Both take contiguous device buffers and return device pointers. The following helper assumes an initialized model and valid, populated device buffers for B samples.

```cpp
bool trainOnDevice(noMlp &model, float *d_inputs, float *d_targets, int B)
{
    model.zero_grad();
    float *d_output = model.forward_device(d_inputs, B);
    if (!d_output)
        return false;

    float *d_inputGrad = model.backward_device(d_targets, B);
    if (!d_inputGrad)
        return false;

    model.step();
    model.zero_grad();
    return cudaDeviceSynchronize() == cudaSuccess;
}
```

For a custom loss, compute `d_outputGrad` from `d_output` and replace the backward call with `model.backward_device(d_outputGrad, B, true)`. A successful `backward_device()` consumes the saved forward pass.

### Pointer ownership and lifetime

| Pointer | Owner | How long to keep it valid |
| --- | --- | --- |
| Input passed to `forward_device()` | Caller | Keep it allocated and unchanged through completion of the matching backward work. For inference only, wait for the forward work. |
| Targets or external gradients passed to `backward_device()` | Caller | Keep them allocated and unchanged until the backward work finishes. |
| Returned output and input gradient | Model | Use or copy the data before another operation reuses the buffer. Never call `cudaFree()` on these pointers. |

CUDA work may still be running when a method returns. The library uses the default stream. Order any work on other streams explicitly. The helper synchronizes for simplicity on success. If you exit early, also wait for outstanding work before reusing or freeing buffers. Closing, reinitializing, or destroying the model invalidates its device pointers.

## Custom weights and biases

Initialization uses orthogonal weights with a fixed random seed of 42, a gain of √2 for hidden layers and 1 for the output layer. Biases start at zero.

Parameters are flattened in layer order. A layer with `I` inputs and `O` outputs has `I * O` weights and `O` biases. For input `k` and output `i`, the weight index is `layer.weight_index + k * layer.node_out + i`. The bias index is `layer.bias_index + i`.

For the example network, `2*8 + 8*4 + 4*1 = 52` weights and `8 + 4 + 1 = 13` biases are required. The getters resize the destination vectors, so you can start with the current values and change selected entries.

```cpp
std::vector<float> weights, biases;
model.getWeights(weights);
model.getBias(biases);

const auto &first = model.layers.front();
weights[first.weight_index] = 0.25f;
biases[first.bias_index] = 0.1f;

model.uploadCustomWeights(weights);
model.uploadCustomBiases(biases);
```

To supply every value yourself, create vectors of lengths `model.weightbuffersize` and `model.biasbuffersize` and fill them before uploading. Each upload requires the exact total count. A mismatched vector prints an error and leaves that parameter buffer unchanged.

Uploads preserve Adam state and pending gradients. For a fresh start, initialize the model first, then upload both arrays before training. Use the getters for current values because the public host buffers are also used as scratch space.

## Checkpoints

Set a directory with `config.checkpoint_adrs` before initialization or call `update_checkpoint_address()` afterward. noMlp stores the pointer without copying its characters. Use a string literal or keep the backing string alive and unchanged while the path is in use.

```cpp
model.update_checkpoint_address("checkpoints/demo");
if (!model.save_checkpoint())
    return 1;

noMlp restored;
restored.init(config);
if (restored.layers.empty())
    return 1;

restored.update_checkpoint_address("checkpoints/demo");
if (!restored.load_checkpoint())
    return 1;
```

Saving creates missing directories and overwrites the following files in the selected directory.

| Files | Contents |
| --- | --- |
| `weights.bin`, `bias.bin` | Model parameters |
| `adam_weights.bin`, `adam_bias.bin` | Adam first and second moments |
| `model_config.txt` | Network widths, endpoints, learning rate, and batch size |
| `adam_config.txt` | Adam beta values and step number |

Loading requires an initialized model with the exact saved `network`. It restores parameters, Adam moments, and the step number. The current learning rate and batch size stay in effect. Choose the same activation and output mode yourself, since neither is saved.

Save between completed updates. Pending gradients and shuffle state are omitted. When loading into a previously used model, call `zero_grad()` and run a fresh forward pass before manual training. Both checkpoint calls return `false` on failure.

## Memory management

Each `noMlp` instance owns its model buffers and Adam state. The destructor calls `close()` automatically. For a local model, leaving scope is enough. Call `model.close()` to release GPU resources earlier, then call `init()` before using it again.

Copy construction and copy assignment are deleted. The class also has no move operations. Pass models by reference, as in `trainOnDevice()`. Finish GPU work and destroy models before resetting the CUDA device. Avoid overlapping calls on the same model. In particular, `train_batch()` uses a shared shuffle generator and device loss accumulator across instances.

## Public API reference

The declarations below follow [noMlp.h](include/noMlp.h). Parameters declared with a non-const vector reference require a named, mutable vector. For host pass failures, check for an empty vector. For device pass failures, check for `nullptr`. CUDA errors can also surface later when work synchronizes.

### Construction and configuration

| Signature | Purpose |
| --- | --- |
| `noMlp() = default` | Construct an empty model. |
| `~noMlp()` | Call `close()` on destruction. |
| `noMlp(const noMlp &) = delete` | Prevent copy construction. |
| `noMlp &operator=(const noMlp &) = delete` | Prevent copy assignment. |
| `void init(modelconfig &model)` | Initialize or replace the model. |
| `void close()` | Release owned CUDA buffers and reset the model configuration. |
| `void update_learning_rate(float lr)` | Set the learning rate used by Adam. |

### Training and prediction

| Signature | Purpose |
| --- | --- |
| `float train_batch(std::vector<float> &inputs, std::vector<float> &targets)` | Train for one shuffled pass and return average loss per sample. |
| `std::vector<float> inference_batch(std::vector<float> &inputs)` | Predict for a dataset in its original order. |
| `std::vector<float> forward(const std::vector<float> &inputs, int batchsize = -1)` | Return predictions for a single batch and save forward state. |
| `std::vector<float> backward(const std::vector<float> &targets, int batchsize = -1, bool external_gradient = false)` | Accumulate parameter gradients and return input gradients. |
| `float *forward_device(float *inputs, int batchsize = -1)` | Run forward on device data and return model-owned predictions. |
| `float *backward_device(float *targets, int batchsize, bool external_gradient = false)` | Accumulate gradients and return model-owned input gradients. |
| `void step()` | Apply one Adam update using the mean accumulated gradient. |
| `void zero_grad()` | Clear accumulated parameter gradients and the sample count. |

### Parameters and checkpoints

| Signature | Purpose |
| --- | --- |
| `void uploadCustomWeights(std::vector<float> &weights)` | Replace all weights and refresh the transposed copy. |
| `void uploadCustomBiases(std::vector<float> &bias)` | Replace all biases. |
| `void getWeights(std::vector<float> &constainer)` | Resize and fill a host vector with current weights. |
| `void getBias(std::vector<float> &constainer)` | Resize and fill a host vector with current biases. |
| `void update_checkpoint_address(const char *path)` | Set the borrowed checkpoint directory path. |
| `bool save_checkpoint()` | Write parameters, optimizer state, and metadata. |
| `bool load_checkpoint()` | Restore a compatible checkpoint into an initialized model. |

### Public types and data members

See [model configuration](#model-configuration) for `modelconfig` and the `activationType` and `outputmode` enums. Each `layerstruct` contains five integers. `node_in` and `node_out` describe that layer's widths. `weight_index`, `bias_index`, and `nodedata_index` are starting offsets in the weight, bias, and per-sample node buffers.

The header also exposes the following `noMlp` state. Treat it as read-only. Replacing pointers or editing dimensions can invalidate the model's allocations.

| Members | Role |
| --- | --- |
| `modeldata`, `layers`, `layers_count`, `activationInt` | Configuration, layer metadata, and internal activation code. |
| `weightbuffersize`, `biasbuffersize`, `nodedatabuffersize` | Counts of weights, biases, and non-input nodes per sample, respectively. |
| `host_outputs`, `host_weights_array`, `host_bias_array` | Host storage reused by model operations. |
| `indices`, `batchInputs`, `batchTargets`, `first_itr` | Shuffle order, temporary training data, and first-call flag. |
| `d_inputs`, `d_target`, `d_outputs`, `d_inputs_grad` | Device input, target, output, and input-gradient storage. |
| `d_weights`, `d_bias`, `column_major_weights`, `colum_index`, `iscolumn_indices_initilized` | Parameters and cached data for transposing weights. |
| `d_nodevals`, `d_preact`, `d_delta` | Layer values, values before activation, and backpropagated derivatives. |
| `active_input_ptr`, `inusebatchsize` | Input pointer and batch size for the saved forward pass. |
| `weights_grad`, `bias_grad`, `accumulated_samples` | Accumulated gradients and sample count. |
| `adam_weights`, `adam_bias`, `adam_step` | Adam moments and step counter. |

### CUDA error helpers

The header defines `nomlp_debug` as `false`. These global helpers are used internally.

| Signature | Behavior |
| --- | --- |
| `bool geterror(const char *label, cudaError_t err)` | Return true on CUDA success, otherwise print an error and return false. |
| `bool checkkernel(const char *label)` | Check `cudaGetLastError()` when debugging is enabled, otherwise return true. |
| `bool checkkernels(const char *label)` | Check `cudaGetLastError()` when debugging is disabled, otherwise return true. |

## Build options and manual linking

Run these commands from the repository root. The [README](README.md) covers the default build and CMake target integration.

- To choose a GPU target, use `cmake -DCMAKE_CUDA_ARCHITECTURES=86 -P build.cmake` for compute capability 8.6. Replace `86` with the architecture you need and use a compatible target for the application.
- To use a separate build directory, run `cmake -DBUILD_DIR=build/alternate -P build.cmake`. Use a fresh directory when changing generators or compilers.
- On Windows, the helper probes MSVC toolsets in descending version order. Failed probes are logged in `build/nvcc-<version>.log`. For a portable toolset, use `cmake -DMSVC_ROOT=C:/path/to/Contents -P build.cmake` with the directory containing `VC/Auxiliary/Build/vcvars64.bat`.
- On Linux, select a supported host compiler on the first configure with `CXX=g++ CUDAHOSTCXX=g++ cmake -P build.cmake`. Substitute the desired compiler executable for both values.

### Install the header and archive

```sh
cmake --install build --config Release --prefix ./stage
```

This installs `stage/include/noMlp.h` and the static library in `stage/lib/`. The project does not install a CMake package configuration. Use [the source target](README.md#link-to-a-cmake-project) or link the archive directly.

### Link a prebuilt archive with nvcc

The library uses CUDA separable compilation. Let `nvcc` handle the final device link. These examples assume the README program is saved as `app.cu` in the repository root and the Release library is in `build/`.

**Windows** (compatible x64 developer shell)

```powershell
nvcc --use-local-env -std=c++17 -rdc=true -Xcompiler=/MD -Iinclude app.cu build\noMlp.lib -o app.exe
.\app.exe
```

**Linux**

```sh
nvcc -std=c++17 -rdc=true -Iinclude app.cu build/libnoMlp.a -o app
./app
```

## Common mistakes and troubleshooting

| Symptom | What to check |
| --- | --- |
| CMake cannot find `nvcc`, `cl`, or `nmake` | Check the Toolkit and host compiler installation. On Windows, the standalone helper selects MSVC only for its own build. Configure the parent app in a compatible x64 developer shell. |
| Unresolved CUDA symbols at link time | Enable CUDA in the parent project and link the `noMlp` target, or use the `nvcc` command above for the final link. |
| `layers` is empty after `init()` | Check positive widths, matching endpoints, positive batch capacity, and available GPU memory. Reduce batch capacity if allocation fails. |
| Training does not change predictions | Set a positive learning rate. For manual training, call `backward()` before `step()` and clear gradients only after the update. |
| `train_batch()` returns zero | Check capacity greater than one and matching, nonempty rows. Zero can indicate either an error or zero loss. |
| Backward returns an empty vector or null pointer | Run a matching forward pass, pass the same batch size explicitly, and check target or gradient length. |
| Classification behaves unexpectedly | Use one output per class and a full target distribution per sample. A single softmax output always equals one. |
| Device results are corrupted | Check buffer sizes, pointer lifetime, and stream ordering. Synchronize and check the CUDA return value to locate asynchronous failures. |
| A checkpoint fails to load | Check the directory path and its lifetime, all six files, and the exact initialized network widths. |
