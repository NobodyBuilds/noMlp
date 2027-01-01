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

noMlp is a lightweight native C++/CUDA MLP library. Its strongest results came from small networks and short batches. On the reinforcement learning network (32 → 64 → 64 → 8), a single prediction took **38.6 µs** in noMlp and **288.8 µs** in eager [PyTorch](https://github.com/pytorch/pytorch). At larger batches, PyTorch often pulled ahead.

**Test environment** · RTX 2050 4 GB, i5-12450HX, 12 GB RAM, Windows 11, NVIDIA driver 610.88, CUDA Toolkit 13.1.80, MSVC 14.38, noMlp `fcf3334`, PyTorch 2.12.0+cu132 and [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn) `3daa6e5`.

Seven architectures used identical seeded inputs, targets and initial parameters, tanh hidden layers and linear outputs. We timed GPU-resident calls with CUDA events after warm-up, using 11 or 31 repetitions per operation. Timings include dispatch overhead. The [full report](benchmarks/BENCHMARK_REPORT.md) includes transfer costs, methodology, distributions and all exclusions.

### FP32 results

Each speedup divides the PyTorch median time by the noMlp median time for the same workload. **Above 1× favors noMlp.** The full sweep compares 80 verified pairs with eager PyTorch.

| Workload | Median speedup | Best noMlp speedup | Best PyTorch speedup | noMlp wins | PyTorch wins |
|---|---:|---:|---:|---:|---:|
| Inference | 1.68× | 8.35× | 8.63× | 58.75% | 41.25% |
| Adam training | 2.60× | 22.61× | 8.70× | 60% | 40% |

The median Adam speedup was **8.67× at batches ≤64** and **0.43× at batches ≥1,024**. Individual maxima are sensitive to scheduling.

**Inference speedup heatmap**

<img width="2880" height="1376" alt="heatmap_inference" src="https://github.com/user-attachments/assets/fe68a4a3-82da-47a7-9976-a436913eeb50" />



### Inference and PyTorch execution modes

| Network | Batch | noMlp ms | Eager ms | noMlp samples/s | Eager samples/s | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Tiny | 1 | 0.0707 | 0.2670 | 14,153 | 3,745 | 3.78× |
| RL | 1 | 0.0386 | 0.2888 | 25,934 | 3,463 | 7.49× |
| RL | 256 | 0.0696 | 0.1260 | 3,676,471 | 2,032,520 | 1.81× |
| Small | 256 | 0.0644 | 0.1159 | 3,972,195 | 2,208,724 | 1.80× |
| Medium | 256 | 0.5509 | 0.3121 | 464,684 | 820,176 | 0.57× |
| Large | 4,096 | 115.20 | 34.42 | 35,557 | 118,991 | 0.30× |

A second run tested native LibTorch and `torch.compile` with CUDA Graphs at batches 1, 256 and 4,096. The table uses the same 20 verified pairs for each mode. Triton was unavailable for the default Inductor backend.

| PyTorch mode | noMlp inference speedup | noMlp inference wins | noMlp Adam speedup | noMlp Adam wins |
|---|---:|---:|---:|---:|
| Eager | 1.79× | 60% | 5.00× | 60% |
| Compiled network | 2.49× | 80% | 3.76× | 60% |
| Native C++ | 1.09× | 55% | 2.44× | 55% |

**Inference latency**

<img width="2880" height="2540" alt="inference_latency - Copy" src="https://github.com/user-attachments/assets/57874d79-2cff-4929-a5c9-9485016607a0" />




### Adam training and convergence

Median milliseconds per operation. The full step includes gradient clearing, forward, backward and the Adam update. Individual components were timed separately, so their medians need not sum to the full step.

| Network / batch | Backend | Forward | Backward | Adam update | Full step |
|---|---|---:|---:|---:|---:|
| RL / 256 | noMlp | 0.029 | 0.150 | 0.016 | 0.188 |
| RL / 256 | PyTorch eager | 0.126 | 0.460 | 0.193 | 1.054 |
| Large / 4,096 | noMlp | 104.60 | 353.81 | 3.17 | 473.16 |
| Large / 4,096 | PyTorch eager | 18.20 | 36.61 | 2.80 | 54.39 |

On the fixed RL batch, both models reduced loss from 1.3366 to 0.5622 after 10 steps and 0.2123 after 50. The 50 synchronized steps took 9.89 ms in noMlp and 60.58 ms in eager PyTorch. This fixed-batch test does not measure generalization.

**Training latency**

<img width="2880" height="2540" alt="train_latency" src="https://github.com/user-attachments/assets/838b2d78-c6ff-49df-ba47-423880ede812" />



### Memory and compute

Buffer memory is shown as allocated / peak MiB. Effective GFLOP/s counts dense matrix operations. The Large noMlp model reserved capacity for 8,192 samples and took 172 seconds to initialize. These figures exclude driver memory and hidden workspaces.

| Network / batch | Backend | Allocated / peak MiB | Inference GFLOP/s | Training GFLOP/s |
|---|---|---:|---:|---:|
| RL / 256 | noMlp | 0.631 / 0.631 | 48.9 | 54.3 |
| RL / 256 | PyTorch eager | 0.188 / 0.501 | 27.1 | 9.7 |
| Large / 4,096 | noMlp | 696.1 / 696.1 | 522.0 | 381.2 |
| Large / 4,096 | PyTorch eager | 160.1 / 320.1 | 1,746.8 | 3,316.5 |

Backward was noMlp’s slowest component in all 38 verified cases at batches ≥1,024. The weight-gradient kernel loops over the batch per weight, making it a good candidate for profiling. The smaller inference advantage against LibTorch also suggests that host dispatch affects small-network results.

)

**Effective GFLOP/s**

<img width="2880" height="2540" alt="inference_gflops" src="https://github.com/user-attachments/assets/0eb87c68-28b7-415c-9f42-fa30bc9c42b6" />




### FP16 inference · tiny-cuda-nn

NVIDIA’s FullyFusedMLP kernel beat eager PyTorch FP16 in **16 of 16** verified pairs (100% vs 0%), with a **4.37× median** and **11.91× maximum** speedup. At width 64 and batch 256 it took 27.39 µs versus 82.91 µs.

The test used two hidden layers of width 64 or 128, 16 inputs and outputs, no biases and batches from 256 to 32,768. The full binding was unavailable, so the suite built NVIDIA’s pinned inference kernel directly. noMlp has no equivalent FP16 path. No cross-precision speedup or tiny-cuda-nn training result is claimed.



### Correctness and reproduction

The first Adam update exceeded the FP64 reference tolerance on Large at batches 16 through 1,024 for noMlp and eager PyTorch. Both additional PyTorch modes failed Large at batch 256. noMlp also failed Medium at batch 16. All 17 failed cases were excluded. The [report](benchmarks/BENCHMARK_REPORT.md) lists the exact cases and analyzes the Medium discrepancy.

Follow the [setup instructions](benchmarks/README.md), then run `python benchmarks/run.py --with-modes`. Regenerate the report and [figures](benchmarks/results/graphs/) from saved measurements with `python benchmarks/report.py`.

## Project status and plans

noMlp is under active development. Planned work includes further CUDA kernel tuning, reducing host–device transfers, and adding an API for selecting CUDA streams.
