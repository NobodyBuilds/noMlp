## What ran

Each case uses the same NumPy PCG64 seed (1729), reset per shape and batch. Weights are independent normal samples scaled by 1/√fan-in. Biases are uniform on [−0.1, 0.1] or zero for both uniform-width tracks. Inputs are standard normal and targets have standard deviation 0.25. Data is generated once per case and copied into each backend, with a transpose for noMlp. The workload uses tanh hidden layers, linear outputs and half the sum of squared residuals divided by batch size. It differentiates the loss directly without reducing a scalar for logging inside the timer. All training includes input gradients. FP32 runs disable TF32 and use no autocast.

- **noMlp** uses `forward_device` for resident inference and training forward. It retains preactivations and produces contiguous device output. The transfer test also wraps this path. The separate vector-only `inference_batch` API is outside this study. Training calls `zero_grad`, forward, `backward_device` and `step` in one C++ call. Adam includes the column-major weight refresh. Raw gradients are sums. Only the validation readback divides them by batch size, matching the normalization inside Adam.
- **PyTorch** runs eager Python `nn.Linear` and `nn.Tanh` with no-grad inference, autograd, set-to-none clearing and fused optimizers. The backward seed is (prediction − target)/batch. This comparison includes framework dispatch and differences between the Python and C++ front ends. It does not measure LibTorch, compiled graphs or the speed of individual GEMM kernels.
- **tiny-nn** uses the upstream CUDA layer functions and their cuBLAS calls on the default stream with reusable buffers. Its initial-delta helper computes prediction − target. Its backward overwrites the batch-averaged parameter gradients. Input gradients are divided by batch for validation. The SGD control uses fused PyTorch SGD. No SGD step receives an Adam speedup.
- **Dual-Backend-MLP** runs the original GPU forward function, Matrix operations, transpose, copies and synchronization. The build extracts the GPU struct and forward function verbatim to avoid Eigen-only host code. The training interface lacks the required input gradient. Backward, update, complete training and convergence are **unsupported** here.
- **tiny-cuda-nn** has a separate bias-free FullyFusedMLP inference track with 16 inputs, 16 outputs, two equal hidden widths and unpadded batches divisible by 256 for the pinned source. The primary sweep probes the optional Python binding. The supplementary suite also compiles the upstream inference kernel directly and compares it to FP16 PyTorch. Neither path receives FP32 ratios. The other tracks train biases even when initially zero. Matching Adam training is unsupported for this adapter. No Tensor Core speedup is inferred from an FP32 measurement.

Adam uses learning rate 0.001, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁶ and zero weight decay. SGD uses 0.001 without momentum or decay. The FP32 inference charts use the PyTorch Adam run as the primary PyTorch control. Both PyTorch controls remain in the data.

## Correctness and timing

An independent FP64 matrix expression and autograd on the GPU compute the scalar objective, outputs and gradients. The first update is computed analytically from the reference gradients. Every element must satisfy |error| ≤ absolute tolerance + relative tolerance × |reference|. The update check compares parameter **changes**. A failed check excludes the entire backend case. Inference-only adapters require output agreement only.

| Quantity | Absolute | Relative |
|---|---:|---:|
| FP32 inference and forward | 3e-5 | 2e-4 |
| Input, weight and bias gradients | 3e-6 | 5e-4 |
| Adam change | 2e-5 | 5e-4 |
| SGD change | 2e-7 | 5e-4 |
| Separate FP16 output | 1e-2 | 1e-2 |

Weights and optimizer state reset after checking. Backend order is shuffled deterministically per case. Each operation gets 12 warm-ups and 31 measured calls, reduced to 5 and 11 for Large or when batch × dense weights exceeds 250 million. The independent CUDA start and stop events use the default stream with synchronization before each trial and at the stop. Intervals can include idle time between host submissions, WDDM scheduling and backend synchronizations. The GPU-resident numbers exclude host transfers. Isolated backward prepares a fresh graph first. Optimizer timing prepares gradients first. Full-step timing includes gradient clearing where required. These independent medians do not add up to a step. Timed updates advance the model on the fixed batch.

The transfer-inclusive tests use a synchronized high-resolution wall timer with preallocated pageable host buffers, input upload, target upload for training, execution and one prediction download. Throughput is batch divided by the median interval. For shorter cases, additional burst rows record per-call averages from 11 groups of eight consecutive calls. Effective GFLOP/s counts 2 × batch × dense weights for forward or inference, 4× for backward and 6× for training. This excludes bias, activation, loss and optimizer arithmetic. Summary files include mean, sample deviation and linearly interpolated p5, p95 and p99. With few trials, extreme percentiles and near ties are noisy.

Loss traces use a separate 50-update run at batch 256 from identical initial values. Elapsed time sums synchronized training calls, excluding the evaluation and transfer used to record loss. These are optimization checks on one fixed batch, with no generalization claim.

## Memory and utilization limits

Native memory counts requested bytes for the actual device buffers, including gradients, states and transpose storage. Peak includes the transient input copy for Dual. These are buffer counts from the allocation paths, excluding allocator rounding, context and hidden workspaces. PyTorch reports live and high-water tensor bytes above the pre-model allocator baseline during the timing phase. The totals are not whole-process VRAM. The Large noMlp model is initialized once at capacity 8,192 and reused with actual batch sizes and reset Adam state. Its fixed allocation is a capacity cost. PyTorch initializes optimizer state lazily, so construction times are not equivalent to first-step latency. Initialization excludes canonical parameter upload and can include first-use costs.

A separate sustained inference probe runs groups of eight for at least 450 ms. NVML samples whole-GPU activity after 200 ms. Driver sampling windows can overlap earlier operations and other applications. CPU usage is process CPU time divided by elapsed time and logical processors. These observations cannot identify kernel occupancy. Power and clocks are uncontrolled. The suite tests batch sizes up to 32,768 for smaller models, 16,384 for Medium and 8,192 for Large to bound runtime and reference memory on this laptop. A maximum at the last tested batch is a lower bound on possible peak throughput.
