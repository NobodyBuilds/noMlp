# noMlp

noMlp is a small multilayer perceptron (MLP) library for C++ and CUDA, built using custom CUDA kernels. It supports single-sample and batched training, external gradient backpropagation, gradient accumulation, and GPU-resident forward and backward passes.

## Features

- Custom CUDA kernels for forward and backward propagation.
- Single-sample and batched training.
- Host and device-pointer APIs.
- External gradient support.
- Gradient accumulation and separate optimizer updates.
- Adam optimizer.
- Linear and softmax output modes.
- Custom weight and bias initialization.
- Model checkpoint saving and loading.

## Build on Windows and Linux

Use CMake 3.24+, the NVIDIA CUDA Toolkit with `nvcc` on PATH, and a CUDA-compatible host compiler. Run this from the repository root on either platform.

```sh
cmake -P build.cmake
```

On Windows, use x64 Visual Studio C++ Build Tools and the Windows SDK. The script tries installed MSVC versions in descending order. Each candidate must compile and link a small CUDA program. Failed probes are logged in `build/nvcc-<version>.log`. If needed, supply a portable Visual Studio root with `cmake -DMSVC_ROOT=C:/path/to/Contents -P build.cmake`.

On Linux, install a C++17 host compiler supported by your CUDA Toolkit and a build tool such as Make. To select a specific host compiler on a fresh build, set `CXX` and `CUDAHOSTCXX` to the same supported compiler before configuring.

The default output is `build/noMlp.lib` on Windows and `build/libnoMlp.a` on Linux. To target a specific GPU, use `cmake -DCMAKE_CUDA_ARCHITECTURES=86 -P build.cmake`. To install the library and header, run `cmake --install build --config Release --prefix path/to/prefix`.

The standard CMake workflow also works on Linux or in a configured developer shell. Use a separate build directory when switching platforms or generators.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
```

CMake applications can enable CXX and CUDA, call `add_subdirectory(noMlp)` and use `target_link_libraries(app PRIVATE noMlp)`. For a manual build, use nvcc for the final device link on each platform.

```powershell
nvcc -std=c++17 -rdc=true -Xcompiler "/std:c++17 /MD" -Iinclude app.cu build\noMlp.lib -o app.exe
```

```sh
nvcc -std=c++17 -rdc=true -Iinclude app.cu build/libnoMlp.a -o app
```

## Model configuration

Set `network` to the node counts from input to output. `node_in` and `node_out` must match the first and last entries.

`batchsize` defines the maximum batch size supported by the initialized model.

```cpp
modelconfig config;

config.node_in = 2;
config.node_out = 1;
config.batchsize = 32;
config.lr = 0.01f;

config.activation = activationType::tanh;
config.output_mode = outputmode::linearMse;

config.network = {2, 8, 4, 1};

noMlp model;
model.init(config);
```

### Activation functions

- `activationType::tanh`
- `activationType::relu`
- `activationType::leakyRelu`
- `activationType::silu`

### Output modes

- `outputmode::linearMse`
- `outputmode::softmaxCrossEntrophy`

## Single-sample training

The forward pass returns the model output. The backward pass calculates and accumulates gradients and returns the input gradients.

Call `step()` to update weights and biases, and `zero_grad()` to clear accumulated gradients.

```cpp
#include "noMlp.h"
#include <vector>
#include <cstdio>

int main()
{
    modelconfig config;

    config.node_in = 2;
    config.node_out = 1;
    config.batchsize = 1;
    config.lr = 0.01f;
    config.network = {2, 4, 1};

    noMlp model;
    model.init(config);

    if (model.layers.empty())
        return 1;

    std::vector<float> input{0.25f, 0.75f};
    std::vector<float> target{1.0f};

    model.zero_grad();

    std::vector<float> output = model.forward(input, 1);

    std::vector<float> input_grad = model.backward(target, 1);

    model.step();
    model.zero_grad();

    if (!output.empty())
        std::printf("prediction: %f\n", output[0]);

    model.close();

    return 0;
}
```

## Batched training

Input samples and targets are stored consecutively in row order.

The input vector must contain `batchsize * node_in` elements, and the target vector must contain `batchsize * node_out` elements.

```cpp
std::vector<float> inputs{
    0.0f, 0.0f,
    0.0f, 1.0f,
    1.0f, 0.0f,
    1.0f, 1.0f
};

std::vector<float> targets{
    0.0f, 1.0f, 1.0f, 0.0f
};

model.zero_grad();

auto outputs = model.forward(inputs, 4);
auto input_grad = model.backward(targets, 4);

model.step();
model.zero_grad();
```

The model must be initialized with a batch size greater than or equal to the requested batch size.

For end-to-end batched training, use `train_batch()`:

```cpp
float loss = model.train_batch(inputs, targets);
```

For batched inference:

```cpp
auto outputs = model.inference_batch(inputs);
```

## Gradient accumulation

Multiple forward and backward passes can be performed before updating the model parameters.

```cpp
model.zero_grad();

for (int i = 0; i < iterations; i++)
{
    model.forward(inputs, batchsize);
    model.backward(targets, batchsize);
}

model.step();
model.zero_grad();
```

The optimizer averages accumulated gradients using the number of accumulated samples.

## External gradients

The backward API supports externally calculated gradients, allowing noMlp models to be integrated into larger neural networks and custom training pipelines.

```cpp
auto outputs = model.forward(inputs, batchsize);

// Calculate the gradient of the loss with respect
// to the model output.

auto input_grad = model.backward(
    output_gradients,
    batchsize,
    true
);
```

Set `external_gradient` to `true` when passing externally calculated gradients instead of targets.

## Device API

The device API accepts and returns CUDA device pointers, allowing intermediate data to remain in GPU memory without unnecessary host-device transfers.

```cpp
float* d_output = model.forward_device(
    d_inputs,
    batchsize
);

float* d_input_grad = model.backward_device(
    d_targets,
    batchsize
);

model.step();
model.zero_grad();
```

External gradients are also supported by the device API.

```cpp
float* d_input_grad = model.backward_device(
    d_output_grad,
    batchsize,
    true
);
```

The input and target buffers must already be allocated in device memory.

The input buffer passed to `forward_device()` must remain allocated and unchanged until the corresponding backward operations finish executing.

Returned device pointers refer to memory owned by the model. Do not free them manually. Subsequent model operations may overwrite their contents.

## Custom weights and biases

Custom weights and biases can be uploaded to an initialized model.

```cpp
model.uploadCustomWeights(weights);
model.uploadCustomBiases(biases);
```

Model weights and biases can also be copied to the host.

```cpp
std::vector<float> weights;
std::vector<float> biases;

model.getWeights(weights);
model.getBias(biases);
```

## Learning rate

The learning rate can be changed after model initialization.

```cpp
model.update_learning_rate(0.001f);
```

## Checkpoints

Set a checkpoint directory before saving or loading. Loading requires an initialized model with a matching network structure.

```cpp
model.update_checkpoint_address("checkpoints/demo");

bool saved = model.save_checkpoint();
bool loaded = model.load_checkpoint();
```

Both checkpoint functions return a boolean indicating success or failure.

## API reference

| Function | Description |
|---|---|
| `init()` | Initialize the model and allocate GPU memory |
| `close()` | Release model resources |
| `forward()` | Forward pass using host data |
| `backward()` | Backward pass using host data |
| `forward_device()` | Forward pass using device data |
| `backward_device()` | Backward pass using device data |
| `train_batch()` | End-to-end batched training |
| `inference_batch()` | Batched inference |
| `step()` | Update weights and biases |
| `zero_grad()` | Clear accumulated gradients |
| `uploadCustomWeights()` | Upload custom weights |
| `uploadCustomBiases()` | Upload custom biases |
| `getWeights()` | Retrieve model weights |
| `getBias()` | Retrieve model biases |
| `update_learning_rate()` | Change the learning rate |
| `update_checkpoint_address()` | Change the checkpoint directory |
| `save_checkpoint()` | Save a model checkpoint |
| `load_checkpoint()` | Load a model checkpoint |

## Memory management

Each model instance maintains its own CUDA buffers, parameters, gradients and optimizer state.

Call `close()` when the model is no longer needed.

```cpp
model.close();
```

## Project status

noMlp is under active development with a focus on CUDA performance, simple APIs and integration into custom neural network architectures.

Planned improvements include:

- Further CUDA kernel optimization.
- Shared memory and matrix multiplication tiling.
- Reduced memory transfers.
- CUDA stream support.
