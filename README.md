# noMlp

noMlp is a lightweight C++17/CUDA library for training and running multilayer perceptrons (MLPs) on NVIDIA GPUs. An MLP is a network of fully connected layers that maps a fixed number of inputs to a fixed number of outputs.

Use noMlp for regression, classification, or as part of a larger CUDA pipeline. It focuses on GPU performance for dense networks. Custom CUDA kernels and a device-pointer API let native applications train models and pass data between GPU operations without copying intermediate results back to the CPU.

## Features

- Train one sample at a time or pass in a whole dataset for mini-batch training with Adam.
- Choose tanh, ReLU, leaky ReLU, or SiLU for hidden layers and linear or softmax outputs.
- Work with C++ vectors or keep inputs, outputs, and gradients on the GPU.
- Supply custom loss gradients, accumulate gradients, and control when parameters update.
- Upload your own weights and biases or save and restore model parameters and Adam state.

## Requirements

- CMake 3.24 or newer and the NVIDIA CUDA Toolkit with `nvcc` on your `PATH`.
- A C++17 host compiler supported by your CUDA Toolkit.
- A CUDA-capable NVIDIA GPU and compatible driver to run the model. Both APIs use CUDA.

## Build the static library

Run the commands from the repository root. Both builds default to Release.

### Windows

Install the x64 Visual Studio C++ Build Tools with MSVC, NMake, and the Windows SDK. Run the build script in PowerShell.

```powershell
cmake -P build.cmake
```

The script tests installed MSVC toolsets with `nvcc` and uses the first compatible one. The output is `build/noMlp.lib`.

### Linux

Install a compatible host compiler such as GCC and a build tool such as Make. Run the build script in a terminal.

```sh
cmake -P build.cmake
```

The output is `build/libnoMlp.a`. See [build options and manual linking](DOCUMENTATION.md#build-options-and-manual-linking) for compiler selection, GPU targets, and installation.

## Link to a CMake project

Place the repository in a `noMlp/` subdirectory of your application. The following `CMakeLists.txt` builds the example below as `app.cu`. This approach builds the library with your app, so you can skip the standalone build.

```cmake
cmake_minimum_required(VERSION 3.24)
project(example LANGUAGES CXX CUDA)

add_subdirectory(noMlp)
add_executable(app app.cu)
target_compile_features(app PRIVATE cuda_std_17)
target_link_libraries(app PRIVATE noMlp)
```

For an existing target, enable CXX and CUDA in the parent project and use your target name in place of `app`. If your code is plain C++, keep your `.cpp` files and omit the `cuda_std_17` line. The `noMlp` target supplies the include directory, C++17 requirement, and CUDA runtime dependency.

## Train a small network

Save this example as `app.cu` next to your application's `CMakeLists.txt`. The network learns to add two inputs from four training pairs. Each call to `train_batch()` makes one pass over the data and updates the model. The final prediction for `(1, 1)` should be close to `2`.

```cpp
#include "noMlp.h"
#include <cstdio>
#include <vector>

int main()
{
    modelconfig config;
    config.node_in = 2;
    config.node_out = 1;
    config.network = {2, 8, 1};
    config.batchsize = 4;
    config.lr = 0.01f;

    noMlp model;
    model.init(config);
    if (model.layers.empty())
        return 1;

    std::vector<float> inputs{0, 0,  0, 1,  1, 0,  1, 1};
    std::vector<float> targets{0, 1, 1, 2};
    for (int epoch = 0; epoch < 200; ++epoch)
        model.train_batch(inputs, targets);

    std::vector<float> sample{1, 1};
    auto prediction = model.inference_batch(sample);
    if (prediction.empty())
        return 1;

    std::printf("1 + 1 = %.3f\n", prediction[0]);
}
```

Build and run from the application directory. On **Windows**, use an x64 Developer PowerShell with an MSVC toolset supported by your CUDA Toolkit.

```powershell
$env:NVCC_PREPEND_FLAGS = "--use-local-env"
cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release
cmake --build build --config Release
.\build\app.exe
```

On **Linux**, build and run from a terminal.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
./build/app
```

See [DOCUMENTATION.md](DOCUMENTATION.md) for the complete API reference, training examples, device memory rules, and troubleshooting.

## Benchmarks

## Project status and plans

noMlp is under active development. Planned work includes further CUDA kernel tuning, reducing host–device transfers, and adding an API for selecting CUDA streams.
