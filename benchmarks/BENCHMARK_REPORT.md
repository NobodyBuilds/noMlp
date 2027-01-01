# noMlp performance on NVIDIA GeForce RTX 2050

The table shows median ratios of PyTorch time to noMlp time. Above 1× favors noMlp. Each verified architecture and batch contributes one equally weighted ratio. The counts use strict inequalities, so ties contribute only to the pair count. Small differences are descriptive and have no significance test.

| Workload | Pairs | noMlp faster | PyTorch faster | All | Batch ≤64 | Batch ≥1024 |
| --- | --- | --- | --- | --- | --- | --- |
| Inference | 80 | 47 | 33 | 1.68× | 3.35× | 0.65× |
| Adam training | 80 | 48 | 32 | 2.60× | 8.67× | 0.43× |
| Inference with copies | 80 | 49 | 31 | 1.45× | 2.82× | 0.86× |
| Adam training with copies | 80 | 48 | 32 | 2.34× | 6.85× | 0.45× |

For Adam training, noMlp’s highest ratio was Tiny at batch 1 (22.61×). The lowest was Large at batch 4,096 (0.11×).

For inference, noMlp’s highest ratio was Uniform128 at batch 32 (8.35×). The lowest was Medium at batch 2,048 (0.12×).

Among 38 verified noMlp batches of 1,024 or more, backward was the longest isolated component in 38, forward in 0 and the optimizer in 0.

The longest recorded noMlp construction among passing cases took 171,987.4 ms for Large at capacity 8,192. Reusing allocations can matter even for a single prediction.

Medium at 4,096 used 73.5 MiB of tracked peak buffers in noMlp and 61.9 MiB in PyTorch Adam. Backward medians were 34.241 ms and 3.811 ms respectively.

Large at 4,096 used 696.1 MiB of tracked peak buffers in noMlp and 320.1 MiB in PyTorch Adam. Backward medians were 353.807 ms and 36.607 ms respectively.

## Matched wins and execution modes

A speedup above 1× means A finished sooner. Maximums are individual observations. The two win columns count strict differences in per-case medians. No speedup crosses precision tracks.

### Full FP32 sweep

| A | B | Task | Pairs | Median B/A time | Best A speedup | Best B speedup | A wins | B wins | Ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| noMlp | PyTorch | inference | 80 | 1.68× | 8.35× | 8.63× | 58.75% | 41.25% | 0 |
| noMlp | PyTorch | train | 80 | 2.60× | 22.61× | 8.70× | 60.00% | 40.00% | 0 |

### PyTorch execution subset and separate FP16 sweep

The FP32 subset uses batches 1, 256 and 4,096 across seven architectures. The FP16 rows cover every tested compatible uniform network and batch. Each pair must pass validation on both sides.

| A | B | Task | Pairs | Median B/A time | Best A speedup | Best B speedup | A wins | B wins | Ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| noMlp | PyTorch | inference | 20 | 1.79× | 7.49× | 6.56× | 60.00% | 40.00% | 0 |
| noMlp | PyTorch | train | 20 | 5.00× | 22.61× | 8.70× | 60.00% | 40.00% | 0 |
| noMlp | PyTorch compiled | inference | 20 | 2.49× | 8.05× | 4.99× | 80.00% | 20.00% | 0 |
| noMlp | PyTorch compiled | train | 20 | 3.76× | 8.20× | 9.50× | 60.00% | 40.00% | 0 |
| noMlp | LibTorch | inference | 20 | 1.09× | 7.82× | 6.67× | 55.00% | 45.00% | 0 |
| noMlp | LibTorch | train | 20 | 2.44× | 9.55× | 9.28× | 55.00% | 45.00% | 0 |
| tiny-cuda-nn kernel | PyTorch FP16 | inference | 16 | 4.37× | 11.91× | 0.60× | 100.00% | 0.00% | 0 |

The supplemental run started 2027-01-01T16:51:59.020317+05:30. It reuses the earlier noMlp and eager measurements. The same GPU, driver, core revision, PyTorch build, seed, objective, validation thresholds and timing routines apply. Power, clocks and system load can vary between sessions. These are pairwise comparisons, not a multiway ranking.

The compiled run uses torch.compile with the cudagraphs backend, static shapes and fullgraph=True on the network. The loss gradient and fused Adam call stay outside the compiled network. Four warm-up inference and training pairs precede validation. Reported latency excludes compilation. The native C++ adapter calls ATen linear, tanh, autograd and fused Adam in the same PyTorch distribution. A full native step uses a single bridge call. Setup costs differ across adapters and exclude the compiled model’s lazy capture.

This machine lacked Triton. The default Inductor backend raised TritonMissing, so no Inductor result is claimed. Graph capture changed the allocator baseline, producing negative deltas in some trials. Compiled-mode memory columns are intentionally blank. The original counter deltas are retained in modes.json for diagnosis. CPU and GPU utilization are separate probes.

### Native and compiled FP32 results

Median GPU-resident milliseconds. The two speedup columns divide that PyTorch mode’s time by noMlp time. See [supplemental distributions](results/modes_summary.csv) for per-stage statistics, percentiles and repeated bursts.

| Network | B | Mode | Infer | noMlp infer | Adam | noMlp Adam | Fwd | Bwd | Opt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tiny | 1 | PyTorch compiled | 0.3113 | 4.41× | 0.7066 | 7.85× | 0.2068 | 0.3348 | 0.1402 |
| Tiny | 1 | LibTorch | 0.0676 | 0.96× | 0.3676 | 4.09× | 0.0734 | 0.2355 | 0.0356 |
| Tiny | 256 | LibTorch | 0.0933 | 1.47× | 0.6052 | 3.21× | 0.0758 | 0.2755 | 0.0369 |
| Tiny | 256 | PyTorch compiled | 0.1628 | 2.57× | 1.5258 | 8.10× | 0.5531 | 0.6922 | 0.3512 |
| Tiny | 4096 | LibTorch | 0.0502 | 0.39× | 0.6287 | 0.77× | 0.0788 | 0.7692 | 0.1300 |
| Tiny | 4096 | PyTorch compiled | 0.3052 | 2.35× | 1.3251 | 1.62× | 0.5398 | 0.6532 | 0.1720 |
| RL | 1 | PyTorch compiled | 0.3103 | 8.05× | 0.7537 | 7.29× | 0.4710 | 0.4035 | 0.1577 |
| RL | 1 | LibTorch | 0.2181 | 5.66× | 0.9359 | 9.05× | 0.3053 | 0.9523 | 0.1198 |
| RL | 256 | PyTorch compiled | 0.1671 | 2.40× | 1.1459 | 6.08× | 0.4578 | 0.6932 | 0.1823 |
| RL | 256 | LibTorch | 0.2212 | 3.18× | 1.3463 | 7.15× | 0.2673 | 1.0322 | 0.1106 |
| RL | 4096 | PyTorch compiled | 0.3021 | 1.58× | 1.5124 | 0.97× | 0.4833 | 0.5396 | 0.1731 |
| RL | 4096 | LibTorch | 0.2068 | 1.08× | 1.0998 | 0.70× | 0.1567 | 0.6953 | 0.1137 |
| Small | 1 | LibTorch | 0.2642 | 7.82× | 1.6138 | 9.55× | 0.3236 | 1.0548 | 0.1567 |
| Small | 1 | PyTorch compiled | 0.1517 | 4.49× | 0.9148 | 5.41× | 0.2559 | 0.3840 | 0.1556 |
| Small | 256 | LibTorch | 0.0708 | 1.10× | 0.7342 | 2.82× | 0.4659 | 0.7722 | 0.1075 |
| Small | 256 | PyTorch compiled | 0.3297 | 5.12× | 2.1299 | 8.20× | 0.5745 | 0.7607 | 0.4221 |
| Small | 4096 | LibTorch | 0.3030 | 0.67× | 1.1622 | 0.53× | 0.2867 | 0.7690 | 0.1024 |
| Small | 4096 | PyTorch compiled | 0.4536 | 1.00× | 1.9333 | 0.88× | 0.5120 | 1.0035 | 0.3727 |
| Medium | 1 | PyTorch compiled | 0.3321 | 2.87× | 1.7804 | 3.50× | 0.5193 | 0.6632 | 0.4116 |
| Medium | 1 | LibTorch | 0.2398 | 2.07× | 1.0433 | 2.05× | 0.1236 | 0.5571 | 0.1833 |
| Medium | 256 | PyTorch compiled | 0.3615 | 0.66× | 1.1244 | 0.47× | 0.5202 | 0.5796 | 0.2795 |
| Medium | 256 | LibTorch | 0.1963 | 0.36× | 0.9798 | 0.41× | 0.2867 | 0.5837 | 0.1812 |
| Medium | 4096 | LibTorch | 1.5176 | 0.15× | 5.1507 | 0.11× | 1.6855 | 3.9117 | 0.2765 |
| Medium | 4096 | PyTorch compiled | 2.0296 | 0.20× | 6.0262 | 0.13× | 2.2159 | 4.3223 | 0.6001 |
| Large | 1 | PyTorch compiled | 1.1315 | 1.52× | 4.6510 | 0.81× | 1.1684 | 1.1580 | 2.2211 |
| Large | 1 | LibTorch | 0.3287 | 0.44× | 3.1119 | 0.54× | 0.3410 | 0.9532 | 2.0213 |
| Large | 4096 | LibTorch | 28.1945 | 0.24× | 51.0106 | 0.11× | 17.0414 | 32.8663 | 2.0684 |
| Large | 4096 | PyTorch compiled | 26.7213 | 0.23× | 49.8115 | 0.11× | 17.1182 | 31.0139 | 2.3542 |
| Uniform64 | 1 | LibTorch | 0.1976 | 4.62× | 0.5878 | 4.01× | 0.1206 | 0.6636 | 0.1085 |
| Uniform64 | 1 | PyTorch compiled | 0.2487 | 5.81× | 0.7831 | 5.34× | 0.2271 | 0.3356 | 0.2103 |
| Uniform64 | 256 | LibTorch | 0.1649 | 3.83× | 0.6483 | 3.48× | 0.2622 | 0.4700 | 0.1055 |
| Uniform64 | 256 | PyTorch compiled | 0.1649 | 3.83× | 0.7485 | 4.02× | 0.4649 | 0.3451 | 0.2243 |
| Uniform64 | 4096 | PyTorch compiled | 0.2550 | 1.27× | 1.4622 | 0.98× | 0.4660 | 0.5263 | 0.1833 |
| Uniform64 | 4096 | LibTorch | 0.1331 | 0.66× | 0.5420 | 0.36× | 0.1475 | 0.4820 | 0.0468 |
| Uniform128 | 1 | LibTorch | 0.2158 | 4.39× | 0.5386 | 4.50× | 0.1062 | 0.3276 | 0.0399 |
| Uniform128 | 1 | PyTorch compiled | 0.2230 | 4.54× | 0.8827 | 7.37× | 0.2264 | 0.3463 | 0.1532 |
| Uniform128 | 256 | PyTorch compiled | 0.3309 | 4.75× | 1.0877 | 4.81× | 0.2998 | 0.3593 | 0.1854 |
| Uniform128 | 256 | LibTorch | 0.2160 | 3.10× | 1.1080 | 4.90× | 0.2661 | 0.4967 | 0.0626 |
| Uniform128 | 4096 | LibTorch | 0.2242 | 0.49× | 0.8888 | 0.43× | 0.2355 | 0.8561 | 0.1058 |
| Uniform128 | 4096 | PyTorch compiled | 0.4822 | 1.06× | 1.5813 | 0.77× | 0.3715 | 0.6984 | 0.1577 |

### FP16 inference only

The full tiny-cuda-nn binding and its recursive dependencies could not be fetched from this machine. The separate benchmark builds the [pinned NVIDIA source](https://github.com/NVlabs/tiny-cuda-nn/blob/3daa6e5b8b8e0fa17971a1a20acfbb3754494b38/src/fully_fused_mlp.cu) directly. The [vendored excerpts](vendor/tcnn_inference.cuh) retain the upstream WMMA inference kernel, launch geometry, shared-memory settings, tanh and identity activation paths. [Host glue](tcnn.cu) supplies minimal matrix views. It measures the native FullyFusedMLP inference path, excluding Python binding, encoding, JIT and training. The original binding-only rows in raw.json remain unavailable. The supplemental rows carry the executed kernel results.

Both paths use 16 inputs and outputs, two hidden layers of width 64 or 128, no biases, FP16 inputs and weights rounded once from the seeded data, and FP16 output. PyTorch uses eager functional linear operations and tanh. Internal accumulation can differ. The reference promotes the same quantized values to FP64. Batches below 256 were skipped without padding. noMlp lacks this FP16 path. No FP16 Adam or noMlp speedup is reported.

| Shape | B | NVIDIA µs | Torch µs | NVIDIA samples/s | Torch samples/s | NVIDIA speedup |
| --- | --- | --- | --- | --- | --- | --- |
| Uniform64 | 256 | 27.39 | 82.91 | 9,345,794 | 3,087,611 | 3.03× |
| Uniform64 | 512 | 22.40 | 140.29 | 22,857,144 | 3,649,635 | 6.26× |
| Uniform64 | 1024 | 40.80 | 148.74 | 25,098,038 | 6,884,682 | 3.65× |
| Uniform64 | 2048 | 21.31 | 253.86 | 96,096,095 | 8,067,566 | 11.91× |
| Uniform64 | 4096 | 40.00 | 171.01 | 102,400,002 | 23,952,095 | 4.28× |
| Uniform64 | 8192 | 26.62 | 288.77 | 307,692,311 | 28,368,795 | 10.85× |
| Uniform64 | 16384 | 50.18 | 208.90 | 326,530,623 | 78,431,374 | 4.16× |
| Uniform64 | 32768 | 79.87 | 385.02 | 410,256,424 | 85,106,381 | 4.82× |
| Uniform128 | 256 | 74.98 | 125.70 | 3,414,426 | 2,036,660 | 1.68× |
| Uniform128 | 512 | 40.16 | 333.82 | 12,749,004 | 1,533,742 | 8.31× |
| Uniform128 | 1024 | 40.13 | 394.43 | 25,518,341 | 2,596,138 | 9.83× |
| Uniform128 | 2048 | 81.79 | 231.39 | 25,039,125 | 8,850,782 | 2.83× |
| Uniform128 | 4096 | 37.89 | 118.78 | 108,108,103 | 34,482,758 | 3.14× |
| Uniform128 | 8192 | 44.03 | 271.20 | 186,046,512 | 30,206,490 | 6.16× |
| Uniform128 | 16384 | 97.18 | 388.10 | 168,587,418 | 42,216,358 | 3.99× |
| Uniform128 | 32768 | 160.77 | 716.80 | 203,821,653 | 45,714,287 | 4.46× |

The NVIDIA kernel and PyTorch control use different host dispatch paths. In particular, these timings include the cost of launching a fused kernel versus separate operations. They cannot isolate Tensor Core performance.

### Excluded supplemental cases

| Shape | Batch | Backend | Status | Reason |
| --- | --- | --- | --- | --- |
| Large | 256 | LibTorch | failed | checks: update |
| Large | 256 | PyTorch compiled | failed | checks: update |

[Mode timings and checks](results/modes.json) · [Validation errors](results/modes_correctness.csv) · [Status and buffer counts](results/modes_cases.csv) · [Loss traces](results/modes_convergence.csv) · [FP16 graph](results/graphs/fp16_kernel.png)

### Figure guide

The README placeholders correspond to the following PNG files. Each also has an SVG version.

[heatmap inference](results/graphs/heatmap_inference.png) · [heatmap train](results/graphs/heatmap_train.png) · [fp32 inference](results/graphs/fp32_inference.png) · [fp32 latency](results/graphs/fp32_latency.png) · [fp32 train](results/graphs/fp32_train.png) · [fp32 infer gflops](results/graphs/fp32_infer_gflops.png) · [fp32 compute](results/graphs/fp32_compute.png) · [fp32 memory](results/graphs/fp32_memory.png) · [fp32 loss](results/graphs/fp32_loss.png) · [fp32 scaling](results/graphs/fp32_scaling.png) · [fp16 kernel](results/graphs/fp16_kernel.png)

## Matched comparisons

Each ratio is control time divided by candidate time. Burst rows cover the shorter cases only. They time eight calls between events, reducing the influence of a synchronization per call.

| Workload | Candidate | Control | Pairs | Candidate wins | Median | Min | Max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Inference | noMlp | PyTorch | 80 | 47 | 1.68× | 0.12× | 8.35× |
| Inference | noMlp | tiny-nn | 80 | 43 | 1.14× | 0.13× | 5.59× |
| Inference | noMlp | Dual-Backend-MLP | 80 | 77 | 2.37× | 0.45× | 7.01× |
| Adam | noMlp | PyTorch | 80 | 48 | 2.60× | 0.11× | 22.61× |
| SGD | tiny-nn | PyTorch SGD | 88 | 67 | 2.62× | 0.52× | 11.81× |
| Inference burst | noMlp | PyTorch | 66 | 46 | 1.80× | 0.29× | 9.62× |
| Adam burst | noMlp | PyTorch | 66 | 48 | 4.35× | 0.21× | 14.02× |

## Batch 256 across all networks

Median GPU-resident milliseconds. All inference columns use the same FP32 task. A dash indicates an unavailable or excluded measurement.

| Network | noMlp infer | Torch infer | Infer ratio | noMlp Adam | Torch Adam | Adam ratio | tiny-nn infer | Dual infer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tiny | 0.0633 | 0.2077 | 3.28× | 0.1884 | 0.9626 | 5.11× | 0.1638 | 0.1793 |
| RL | 0.0696 | 0.1260 | 1.81× | 0.1884 | 1.0544 | 5.60× | 0.2225 | 0.2141 |
| Small | 0.0644 | 0.1159 | 1.80× | 0.2599 | 1.2687 | 4.88× | 0.1569 | 0.1476 |
| Medium | 0.5509 | 0.3121 | 0.57× | 2.3777 | 1.7571 | 0.74× | 0.1853 | 1.3158 |
| Large | — | — | — | — | — | — | 1.2554 | 10.9220 |
| Uniform64 | 0.0430 | 0.1096 | 2.55× | 0.1864 | 1.0742 | 5.76× | 0.0738 | 0.1126 |
| Uniform128 | 0.0696 | 0.1238 | 1.78× | 0.2263 | 1.5174 | 6.71× | 0.0778 | 0.1454 |

![Adam training speedups](results/graphs/heatmap_train.png)

## Coverage and correctness

Maximum absolute errors below include failed validation attempts. An unsupported track has no timing. The two PyTorch entries provide matched optimizer controls. Dual covers inference only.

| Backend | Track | Pass | Fail | OOM | Unsupported | Unavailable | Output | Input grad | dW | db | Update |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dual-Backend-MLP | none | 88 | 0 | 0 | 0 | 0 | 5.84e-06 | — | — | — | — |
| PyTorch | Adam | 81 | 7 | 0 | 0 | 0 | 5.84e-06 | 3.64e-07 | 1.22e-06 | 4.52e-07 | 3.44e-05 |
| PyTorch SGD | SGD | 88 | 0 | 0 | 0 | 0 | 5.84e-06 | 3.64e-07 | 1.22e-06 | 4.52e-07 | 5.90e-08 |
| noMlp | Adam | 80 | 8 | 0 | 0 | 0 | 5.28e-06 | 1.13e-06 | 4.31e-06 | 2.90e-06 | 1.27e-04 |
| tiny-cuda-nn | FP16 | 0 | 0 | 0 | 72 | 16 | — | — | — | — | — |
| tiny-nn | SGD | 88 | 0 | 0 | 0 | 0 | 5.84e-06 | 3.64e-07 | 1.22e-06 | 5.99e-07 | 5.90e-08 |

**Primary sweep only.** The tiny-cuda-nn Python binding was unavailable. See the separate FP16 kernel track when supplemental results are present.

### Cases excluded from timing

| Shape | Batch | Backend | Status | Reason |
| --- | --- | --- | --- | --- |
| Medium | 16 | noMlp | failed | update 2.572e-05 (1.28× tolerance) |
| Large | 16 | noMlp | failed | update 1.270e-04 (6.35× tolerance) |
| Large | 16 | PyTorch | failed | update 3.094e-05 (1.54× tolerance) |
| Large | 32 | PyTorch | failed | update 3.442e-05 (1.71× tolerance) |
| Large | 32 | noMlp | failed | update 9.933e-05 (4.96× tolerance) |
| Large | 64 | PyTorch | failed | update 3.193e-05 (1.59× tolerance) |
| Large | 64 | noMlp | failed | update 5.879e-05 (2.93× tolerance) |
| Large | 128 | PyTorch | failed | update 2.182e-05 (1.09× tolerance) |
| Large | 128 | noMlp | failed | update 4.087e-05 (2.04× tolerance) |
| Large | 256 | noMlp | failed | update 4.902e-05 (2.45× tolerance) |
| Large | 256 | PyTorch | failed | update 2.462e-05 (1.23× tolerance) |
| Large | 512 | noMlp | failed | update 3.404e-05 (1.70× tolerance) |
| Large | 512 | PyTorch | failed | update 2.218e-05 (1.10× tolerance) |
| Large | 1024 | PyTorch | failed | update 2.141e-05 (1.07× tolerance) |
| Large | 1024 | noMlp | failed | update 2.728e-05 (1.36× tolerance) |

A first-update error can exceed tolerance even when gradients pass. Adam divides by |gradient| + ε on step one, making small gradients sensitive to rounding. Each failing case needs individual investigation.

### Medium, batch 16 · independent Adam replay

A separate replay examined noMlp’s largest first-update error, at layer 1 weight [163, 738] (zero-based parameter indices). The FP64 gradient was -1.0573472e-07 and the measured gradient was -1.3810322e-07. The reference update was 9.5623947e-05 and noMlp produced 0.00012134481. Evaluating Adam analytically on noMlp’s own gradients gave a maximum absolute update discrepancy of 7.62e-09 across the model, compared with 2.57e-05 against the FP64 gradients. This diagnostic does not reinstate any excluded case or establish the cause for other shapes.

## Hardware and software

| Component | Recorded value |
| --- | --- |
| Run started | 2027-01-01T11:41:22.478436+05:30 |
| GPU | NVIDIA GeForce RTX 2050 · 4,096 MiB · SM 86 · 16 multiprocessors |
| CPU | 12th Gen Intel(R) Core(TM) i5-12450HX · 12 logical processors |
| Physical RAM visible | 11.73 GiB |
| Operating system | Windows-11-10.0.26300-SP0 |
| NVIDIA driver | 610.88 |
| CUDA toolkits | Cuda compilation tools, release 13.1, V13.1.80 / Build cuda_13.1.r13.1/compiler.36836380_0 |
| Release compiler | C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/MSVC/14.38.33130/bin/Hostx64/x64/cl.exe · C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1/bin/nvcc.exe |
| Build tool | cmake version 4.5.2 |
| Python | 3.14.5 · NumPy 2.4.6 · Pillow 12.2.0 |
| noMlp | fcf3334777e1b6856b2d977201381924ea625d1b · clean core |
| PyTorch | 2.12.0+cu132 · CUDA 13.2 · 7661cd9c6b841b62b7f411aa52ec51f05457263b |
| tiny-nn source pin | 05e55c755b2ba82ea037b0def55df2e09c0050c0 |
| Dual-Backend-MLP source pin | 8ba5149f7536ac50166befa5bf96083ce800ec2f |
| tiny-cuda-nn source pin | 3daa6e5b8b8e0fa17971a1a20acfbb3754494b38 |

### Network shapes

| Name | Widths | FP32 parameters | Batches requested |
| --- | --- | --- | --- |
| Tiny | 4 → 16 → 2 | 114 | 1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 |
| RL | 32 → 64 → 64 → 8 | 6,792 | 1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 |
| Small | 64 → 128 → 128 → 16 | 26,896 | 1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 |
| Medium | 784 → 512 → 256 → 10 | 535,818 | 1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384 |
| Large | 1024 → 2048 → 2048 → 512 | 7,344,640 | 1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192 |
| Uniform64 | 16 → 64 → 64 → 16 | 6,288 | 1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 |
| Uniform128 | 16 → 128 → 128 → 16 | 20,752 | 1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 |

## Scaling and memory

Peak rates are observed single-call throughput within the tested range. The final three columns show independently measured component latencies at the largest passing batch.

| Shape | Best infer/s | Best train/s | Median Adam ratio | Peak MiB | Last pass B | Fwd ms | Bwd ms | Step ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tiny | 57,347,670 at 32768 | 7,609,988 at 2048 | 6.74× | 8.252 | 32768 | 0.5663 | 5.2621 | 0.0655 |
| RL | 24,786,986 at 32768 | 2,757,908 at 32768 | 4.05× | 61.154 | 32768 | 1.3300 | 10.5284 | 0.0803 |
| Small | 9,387,864 at 32768 | 1,930,385 at 32768 | 3.04× | 122.614 | 32768 | 3.5079 | 13.4646 | 0.1055 |
| Medium | 510,888 at 8192 | 116,833 at 16384 | 0.37× | 257.383 | 16384 | 31.9140 | 120.0609 | 0.2703 |
| Large | 35,844 at 8192 | 8,657 at 4096 | 0.13× | 696.070 | 8192 | 227.6891 | 701.3714 | 3.1314 |
| Uniform64 | 24,483,549 at 32768 | 2,820,875 at 8192 | 4.46× | 62.143 | 32768 | 1.3414 | 10.3977 | 0.0756 |
| Uniform128 | 9,529,482 at 32768 | 2,108,454 at 32768 | 3.55× | 110.473 | 32768 | 3.4324 | 13.3632 | 0.1248 |

### Best and worst observed rates

B denotes batch size. Throughput extremes span different amounts of work per sample. Memory and construction describe the model across its cases, including training buffers where applicable.

| Run | Workload | Highest samples/s | Lowest samples/s | Max peak MiB | Median init ms |
| --- | --- | --- | --- | --- | --- |
| Dual-Backend-MLP | inference | Tiny B32768 · 126,108,369 | Large B1 · 809 | 408.02 | 0.46 |
| PyTorch | inference | Tiny B32768 · 206,868,688 | Medium B1 · 3,014 | 528.07 | 0.91 |
| PyTorch | Adam | Tiny B32768 · 34,123,097 | Large B1 · 285 | 528.07 | 0.91 |
| PyTorch SGD | inference | Tiny B32768 · 173,913,040 | Large B1 · 2,925 | 472.04 | 0.89 |
| PyTorch SGD | SGD | Tiny B32768 · 37,010,266 | Medium B1 · 443 | 472.04 | 0.89 |
| noMlp | inference | Tiny B32768 · 57,347,670 | Large B1 · 1,347 | 696.07 | 3.21 |
| noMlp | Adam | Tiny B2048 · 7,609,988 | Large B1 · 174 | 696.07 | 3.21 |
| tiny-nn | inference | Tiny B16384 · 213,333,323 | Large B1 · 3,403 | 424.04 | 0.73 |
| tiny-nn | SGD | Tiny B8192 · 21,280,133 | Large B1 · 578 | 424.04 | 0.73 |

An empty 1-thread kernel took a median 9.77 µs per host submission and 10.58 µs including final synchronization across 15 groups of 256 launches after 100 warm-ups. This is a driver and queue probe. It cannot be subtracted from individual library timings.

## Hypotheses and optimization experiments

1. For small batches, Python dispatch and CUDA scheduling may dominate. Use the CUDA Graph and native LibTorch results alongside eager mode. Check the burst rows for sensitivity to synchronization.
2. In [backpropbatched.cu](../src/backpropbatched.cu), each weight-gradient thread loops over the batch. Test tiled reductions or a GEMM implementation first where backward dominates. Profile memory traffic and active warps to distinguish causes.
3. [step.cu](../src/step.cu) refreshes the transposed weights after every Adam update. Time that kernel separately before testing a fused layout update. The index and duplicate weight arrays also consume memory.
4. [wb.h](../src/wb.h) performs CPU orthogonalization before custom weights are loaded. Profile that stage during large-model construction and consider an explicit supplied-weights initialization path.

## Timing variability

A high p95 relative to the median indicates that some individual calls ran much slower. The worst column is the largest within-case ratio. It can reflect scheduling, contention or clock changes.

| Run | Operation | Cases | Median p95 / p50 | Worst p95 / p50 |
| --- | --- | --- | --- | --- |
| Dual-Backend-MLP | inference | 88 | 1.27× | 8.87× |
| PyTorch | inference | 81 | 1.45× | 3.37× |
| PyTorch | train | 81 | 1.43× | 4.40× |
| PyTorch SGD | inference | 88 | 1.30× | 6.12× |
| PyTorch SGD | train | 88 | 1.39× | 2.38× |
| noMlp | inference | 80 | 1.18× | 8.00× |
| noMlp | train | 80 | 1.18× | 12.12× |
| tiny-nn | inference | 88 | 1.31× | 4.68× |
| tiny-nn | train | 88 | 1.24× | 3.68× |

## Fixed-batch convergence

| Shape | Run | Optimizer | Initial | After 50 | Training ms |
| --- | --- | --- | --- | --- | --- |
| Tiny | PyTorch | Adam | 0.397403 | 0.158720 | 47.85 |
| Tiny | tiny-nn | SGD | 0.397403 | 0.331612 | 16.15 |
| Tiny | noMlp | Adam | 0.397403 | 0.158720 | 9.14 |
| Tiny | PyTorch SGD | SGD | 0.397403 | 0.331612 | 53.13 |
| RL | PyTorch SGD | SGD | 1.336614 | 1.135774 | 44.98 |
| RL | tiny-nn | SGD | 1.336614 | 1.135774 | 23.82 |
| RL | PyTorch | Adam | 1.336614 | 0.212299 | 60.58 |
| RL | noMlp | Adam | 1.336614 | 0.212299 | 9.89 |
| Small | PyTorch SGD | SGD | 2.273672 | 1.939259 | 60.70 |
| Small | noMlp | Adam | 2.273672 | 0.246047 | 11.98 |
| Small | tiny-nn | SGD | 2.273672 | 1.939259 | 23.62 |
| Small | PyTorch | Adam | 2.273672 | 0.246047 | 56.52 |
| Medium | noMlp | Adam | 1.599857 | 0.000911 | 175.73 |
| Medium | PyTorch | Adam | 1.599857 | 0.000911 | 60.69 |
| Medium | tiny-nn | SGD | 1.599857 | 1.251548 | 34.32 |
| Medium | PyTorch SGD | SGD | 1.599857 | 1.251548 | 61.21 |
| Large | PyTorch SGD | SGD | 77.414756 | 41.807937 | 233.84 |
| Large | tiny-nn | SGD | 77.414757 | 41.807937 | 240.23 |
| Uniform64 | PyTorch SGD | SGD | 1.954170 | 1.668681 | 49.24 |
| Uniform64 | noMlp | Adam | 1.954170 | 0.496475 | 8.68 |
| Uniform64 | PyTorch | Adam | 1.954170 | 0.496475 | 61.39 |
| Uniform64 | tiny-nn | SGD | 1.954170 | 1.668681 | 19.30 |
| Uniform128 | PyTorch | Adam | 2.419045 | 0.432230 | 73.45 |
| Uniform128 | noMlp | Adam | 2.419045 | 0.432230 | 13.52 |
| Uniform128 | tiny-nn | SGD | 2.419045 | 1.788468 | 11.98 |
| Uniform128 | PyTorch SGD | SGD | 2.419045 | 1.788468 | 68.03 |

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

## Reproduction and data

Run `python benchmarks/run.py --with-modes` from the repository root. Run `python benchmarks/report.py` to regenerate the tables and plots from [raw.json](results/raw.json) and [modes.json](results/modes.json) without CUDA. See [setup](README.md) for dependencies and optional adapters.

[Case status and memory](results/cases.csv) · [Correctness](results/correctness.csv) · [All repetitions](results/timings.csv) · [Summary CSV](results/summary.csv) · [Summary JSON](results/summary.json) · [Loss traces](results/convergence.csv) · [PNG and SVG plots](results/graphs/)

## Detailed verified timings

All latency columns use milliseconds. E2E includes host transfers. PyTorch denotes the Adam control unless marked SGD. tiny-nn uses SGD. The speedup column compares only matching optimizers.

### Tiny

| Batch | Track | Infer | Fwd | Bwd | Opt | Train | Infer E2E | Train E2E | Infer/s | Train/s | Train vs Torch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Dual-Backend-MLP | 0.0942 | — | — | — | — | 0.1035 | — | 10,615 | — | — | 0.001 |
| 1 | PyTorch | 0.2670 | 0.2124 | 1.0742 | 0.4103 | 2.0337 | 0.2370 | 1.8995 | 3,745 | 492 | 1.00× | 0.013 |
| 1 | PyTorch SGD | 0.0819 | 0.0941 | 0.6728 | 0.2234 | 1.0168 | 0.1272 | 0.9886 | 12,207 | 983 | 1.00× | 0.007 |
| 1 | noMlp | 0.0707 | 0.0223 | 0.0870 | 0.0541 | 0.0900 | 0.1104 | 0.2653 | 14,153 | 11,117 | 22.61× | 0.003 |
| 1 | tiny-nn | 0.1188 | 0.1165 | 0.0686 | 0.0369 | 0.2980 | 0.0715 | 0.3647 | 8,419 | 3,356 | 3.41× | 0.001 |
| 16 | Dual-Backend-MLP | 0.1669 | — | — | — | — | 0.1861 | — | 95,859 | — | — | 0.003 |
| 16 | PyTorch | 0.0727 | 0.2274 | 0.5306 | 0.2089 | 1.2432 | 0.4560 | 1.0888 | 220,070 | 12,870 | 1.00× | 0.015 |
| 16 | PyTorch SGD | 0.1884 | 0.2242 | 0.7997 | 0.2009 | 1.3220 | 0.3205 | 1.4775 | 84,918 | 12,103 | 1.00× | 0.009 |
| 16 | noMlp | 0.0266 | 0.0470 | 0.0342 | 0.0448 | 0.0990 | 0.0536 | 0.1223 | 600,962 | 161,551 | 12.55× | 0.007 |
| 16 | tiny-nn | 0.1014 | 0.1915 | 0.1022 | 0.0369 | 0.2942 | 0.0620 | 0.2406 | 157,828 | 54,389 | 4.49× | 0.004 |
| 32 | Dual-Backend-MLP | 0.1045 | — | — | — | — | 0.0900 | — | 306,091 | — | — | 0.006 |
| 32 | PyTorch | 0.2406 | 0.2877 | 1.0014 | 0.2847 | 1.9201 | 0.2827 | 1.0456 | 132,979 | 16,666 | 1.00× | 0.018 |
| 32 | PyTorch SGD | 0.2468 | 0.2939 | 0.9500 | 0.2202 | 1.4520 | 0.3784 | 1.6262 | 129,668 | 22,038 | 1.00× | 0.012 |
| 32 | noMlp | 0.1146 | 0.0345 | 0.0519 | 0.0510 | 0.2642 | 0.0607 | 0.1577 | 279,252 | 121,139 | 7.27× | 0.011 |
| 32 | tiny-nn | 0.0473 | 0.0481 | 0.0898 | 0.0266 | 0.1229 | 0.0514 | 0.1620 | 676,590 | 260,349 | 11.81× | 0.006 |
| 64 | Dual-Backend-MLP | 0.1472 | — | — | — | — | 0.2450 | — | 434,783 | — | — | 0.012 |
| 64 | PyTorch | 0.0717 | 0.2435 | 0.5951 | 0.2512 | 0.9736 | 0.2878 | 1.1269 | 892,857 | 65,733 | 1.00× | 0.024 |
| 64 | PyTorch SGD | 0.0738 | 0.2939 | 0.8017 | 0.2222 | 0.8653 | 0.3118 | 1.6659 | 867,303 | 73,964 | 1.00× | 0.019 |
| 64 | noMlp | 0.0371 | 0.0696 | 0.1127 | 0.0516 | 0.1073 | 0.1030 | 0.2470 | 1,725,626 | 596,303 | 9.07× | 0.019 |
| 64 | tiny-nn | 0.1024 | 0.0471 | 0.0809 | 0.0246 | 0.1229 | 0.0852 | 0.1675 | 625,000 | 520,833 | 7.04× | 0.012 |
| 128 | Dual-Backend-MLP | 0.1454 | — | — | — | — | 0.1846 | — | 880,282 | — | — | 0.022 |
| 128 | PyTorch | 0.1628 | 0.2273 | 0.9503 | 0.2888 | 1.9067 | 0.3861 | 1.1552 | 786,164 | 67,132 | 1.00× | 0.039 |
| 128 | PyTorch SGD | 0.2055 | 0.2417 | 0.4555 | 0.1864 | 1.1489 | 0.2940 | 1.3333 | 622,859 | 111,408 | 1.00× | 0.033 |
| 128 | noMlp | 0.0224 | 0.0526 | 0.1116 | 0.0512 | 0.0901 | 0.1702 | 0.2238 | 5,714,286 | 1,420,455 | 21.16× | 0.035 |
| 128 | tiny-nn | 0.1126 | 0.0502 | 0.1970 | 0.0686 | 0.3185 | 0.2729 | 0.5345 | 1,136,364 | 401,929 | 3.61× | 0.023 |
| 256 | Dual-Backend-MLP | 0.1793 | — | — | — | — | 0.2307 | — | 1,427,552 | — | — | 0.044 |
| 256 | PyTorch | 0.2077 | 0.0862 | 0.4311 | 0.2048 | 0.9626 | 0.3204 | 0.9868 | 1,232,666 | 265,957 | 1.00× | 0.068 |
| 256 | PyTorch SGD | 0.0760 | 0.0920 | 0.4681 | 0.1219 | 0.8827 | 0.1238 | 0.9915 | 3,368,421 | 290,023 | 1.00× | 0.062 |
| 256 | noMlp | 0.0633 | 0.0666 | 0.1105 | 0.0491 | 0.1884 | 0.0674 | 0.2642 | 4,042,446 | 1,358,696 | 5.11× | 0.067 |
| 256 | tiny-nn | 0.1638 | 0.0645 | 0.1349 | 0.0258 | 0.3809 | 0.0501 | 0.5454 | 1,562,805 | 672,043 | 2.32× | 0.046 |
| 512 | Dual-Backend-MLP | 0.1903 | — | — | — | — | 0.2109 | — | 2,690,432 | — | — | 0.087 |
| 512 | PyTorch | 0.0913 | 0.1700 | 0.5140 | 0.2020 | 0.7484 | 0.1573 | 0.8987 | 5,610,098 | 684,112 | 1.00× | 0.127 |
| 512 | PyTorch SGD | 0.1311 | 0.3759 | 0.7652 | 0.2236 | 0.9748 | 0.5069 | 1.3280 | 3,906,250 | 525,210 | 1.00× | 0.121 |
| 512 | noMlp | 0.0471 | 0.0345 | 0.0963 | 0.0163 | 0.1107 | 0.0736 | 0.1766 | 10,869,565 | 4,626,952 | 6.76× | 0.131 |
| 512 | tiny-nn | 0.1198 | 0.1179 | 0.1587 | 0.0717 | 0.3028 | 0.1568 | 0.3387 | 4,273,504 | 1,690,796 | 3.22× | 0.091 |
| 1024 | Dual-Backend-MLP | 0.0891 | — | — | — | — | 0.2313 | — | 11,494,253 | — | — | 0.173 |
| 1024 | PyTorch | 0.2250 | 0.2265 | 0.7264 | 0.2615 | 1.5930 | 0.1449 | 1.6281 | 4,551,920 | 642,816 | 1.00× | 0.244 |
| 1024 | PyTorch SGD | 0.3511 | 0.1853 | 0.5601 | 0.1423 | 1.1653 | 0.2655 | 1.4042 | 2,916,515 | 878,735 | 1.00× | 0.238 |
| 1024 | noMlp | 0.0410 | 0.0379 | 0.1608 | 0.0246 | 0.2364 | 0.0737 | 0.2656 | 25,000,001 | 4,330,762 | 6.74× | 0.260 |
| 1024 | tiny-nn | 0.0484 | 0.0461 | 0.1085 | 0.0741 | 0.1595 | 0.1678 | 0.3758 | 21,164,021 | 6,421,834 | 7.31× | 0.181 |
| 2048 | Dual-Backend-MLP | 0.1075 | — | — | — | — | 0.1259 | — | 19,047,619 | — | — | 0.345 |
| 2048 | PyTorch | 0.2040 | 0.1075 | 0.4588 | 0.1361 | 0.9114 | 0.2570 | 0.9191 | 10,040,791 | 2,247,191 | 1.00× | 0.479 |
| 2048 | PyTorch SGD | 0.2048 | 0.2209 | 0.8244 | 0.2038 | 1.1439 | 0.2981 | 0.8184 | 10,000,000 | 1,790,360 | 1.00× | 0.473 |
| 2048 | noMlp | 0.0461 | 0.1024 | 0.2261 | 0.0776 | 0.2691 | 0.1199 | 0.3899 | 44,444,444 | 7,609,988 | 3.39× | 0.518 |
| 2048 | tiny-nn | 0.0512 | 0.1075 | 0.2468 | 0.0266 | 0.3533 | 0.2457 | 0.3442 | 40,000,001 | 5,797,101 | 3.24× | 0.360 |
| 4096 | Dual-Backend-MLP | 0.1933 | — | — | — | — | 0.2399 | — | 21,188,544 | — | — | 0.688 |
| 4096 | PyTorch | 0.0839 | 0.1077 | 0.4381 | 0.1452 | 0.8522 | 0.2678 | 0.9961 | 48,817,697 | 4,806,429 | 1.00× | 0.947 |
| 4096 | PyTorch SGD | 0.0676 | 0.2527 | 0.6145 | 0.2028 | 0.6687 | 0.2981 | 0.9557 | 60,606,060 | 6,125,574 | 1.00× | 0.941 |
| 4096 | noMlp | 0.1300 | 0.1290 | 0.6656 | 0.0502 | 0.8182 | 0.2131 | 0.9890 | 31,519,331 | 5,006,258 | 1.04× | 1.034 |
| 4096 | tiny-nn | 0.1993 | 0.0840 | 0.1864 | 0.1116 | 0.2867 | 0.2683 | 0.3306 | 20,549,044 | 14,285,714 | 2.33× | 0.720 |
| 8192 | Dual-Backend-MLP | 0.2273 | — | — | — | — | 0.2546 | — | 36,036,036 | — | — | 1.376 |
| 8192 | PyTorch | 0.0842 | 0.0932 | 0.7107 | 0.2835 | 0.7076 | 0.3113 | 1.3124 | 97,301,406 | 11,577,424 | 1.00× | 1.885 |
| 8192 | PyTorch SGD | 0.0777 | 0.0899 | 0.5181 | 0.1116 | 0.5601 | 0.1928 | 0.8092 | 105,436,569 | 14,625,229 | 1.00× | 1.879 |
| 8192 | noMlp | 0.1475 | 0.1618 | 1.1199 | 0.0314 | 1.2882 | 0.2572 | 1.5834 | 55,555,554 | 6,359,300 | 0.55× | 2.065 |
| 8192 | tiny-nn | 0.1178 | 0.1179 | 0.3028 | 0.0360 | 0.3850 | 0.1195 | 0.4623 | 69,565,216 | 21,280,133 | 1.46× | 1.438 |
| 16384 | Dual-Backend-MLP | 0.1341 | — | — | — | — | 0.2228 | — | 122,137,411 | — | — | 2.751 |
| 16384 | PyTorch | 0.2335 | 0.2398 | 0.7243 | 0.2346 | 1.4447 | 0.3528 | 0.8891 | 70,165,822 | 11,340,480 | 1.00× | 3.760 |
| 16384 | PyTorch SGD | 0.1874 | 0.0829 | 0.4925 | 0.1380 | 0.6875 | 0.2345 | 1.0488 | 87,431,696 | 23,832,798 | 1.00× | 3.754 |
| 16384 | noMlp | 0.2989 | 0.2907 | 2.4873 | 0.0869 | 2.7730 | 0.4426 | 3.0714 | 54,817,985 | 5,908,420 | 0.52× | 4.127 |
| 16384 | tiny-nn | 0.0768 | 0.0757 | 0.7373 | 0.0345 | 0.8568 | 0.2378 | 1.0250 | 213,333,323 | 19,122,315 | 0.80× | 2.876 |
| 32768 | Dual-Backend-MLP | 0.2598 | — | — | — | — | 0.4657 | — | 126,108,369 | — | — | 5.501 |
| 32768 | PyTorch | 0.1584 | 0.1454 | 0.7549 | 0.3059 | 0.9603 | 0.4738 | 1.6248 | 206,868,688 | 34,123,097 | 1.00× | 7.510 |
| 32768 | PyTorch SGD | 0.1884 | 0.1648 | 0.5632 | 0.1433 | 0.8854 | 0.4001 | 1.3401 | 173,913,040 | 37,010,266 | 1.00× | 7.504 |
| 32768 | noMlp | 0.5714 | 0.5663 | 5.2621 | 0.0655 | 5.5224 | 0.8239 | 5.9145 | 57,347,670 | 5,933,618 | 0.17× | 8.252 |
| 32768 | tiny-nn | 0.1731 | 0.1710 | 1.4713 | 0.0819 | 1.6773 | 0.3828 | 2.0106 | 189,349,105 | 19,536,019 | 0.53× | 5.751 |

### RL

| Batch | Track | Infer | Fwd | Bwd | Opt | Train | Infer E2E | Train E2E | Infer/s | Train/s | Train vs Torch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Dual-Backend-MLP | 0.1056 | — | — | — | — | 0.1275 | — | 9,470 | — | — | 0.053 |
| 1 | PyTorch | 0.2888 | 0.1771 | 0.7363 | 0.1260 | 0.9280 | 0.3110 | 1.1823 | 3,463 | 1,078 | 1.00× | 0.115 |
| 1 | PyTorch SGD | 0.0889 | 0.4702 | 0.6462 | 0.1371 | 1.1643 | 0.1371 | 0.9491 | 11,249 | 859 | 1.00× | 0.058 |
| 1 | noMlp | 0.0386 | 0.0195 | 0.0544 | 0.0287 | 0.1034 | 0.0631 | 0.1312 | 25,934 | 9,669 | 8.97× | 0.156 |
| 1 | tiny-nn | 0.0591 | 0.0598 | 0.0931 | 0.0430 | 0.1464 | 0.1022 | 0.2044 | 16,910 | 6,829 | 7.95× | 0.053 |
| 16 | Dual-Backend-MLP | 0.2734 | — | — | — | — | 0.2276 | — | 58,521 | — | — | 0.072 |
| 16 | PyTorch | 0.1330 | 0.3246 | 0.6800 | 0.2734 | 1.5677 | 0.1789 | 1.0804 | 120,279 | 10,206 | 1.00× | 0.135 |
| 16 | PyTorch SGD | 0.1047 | 0.1097 | 0.6810 | 0.1494 | 0.8910 | 0.2297 | 1.2024 | 152,858 | 17,957 | 1.00× | 0.078 |
| 16 | noMlp | 0.0694 | 0.1444 | 0.0543 | 0.0328 | 0.2026 | 0.0878 | 0.1806 | 230,627 | 78,976 | 7.74× | 0.184 |
| 16 | tiny-nn | 0.0807 | 0.0614 | 0.1087 | 0.0891 | 0.2529 | 0.2086 | 0.4918 | 198,177 | 63,259 | 3.52× | 0.073 |
| 32 | Dual-Backend-MLP | 0.1135 | — | — | — | — | 0.3326 | — | 282,008 | — | — | 0.092 |
| 32 | PyTorch | 0.1024 | 0.2014 | 0.4946 | 0.2130 | 1.2575 | 0.3107 | 1.0514 | 312,500 | 25,447 | 1.00× | 0.159 |
| 32 | PyTorch SGD | 0.5100 | 0.3275 | 0.9819 | 0.1690 | 0.9636 | 0.3870 | 1.7581 | 62,751 | 33,209 | 1.00× | 0.103 |
| 32 | noMlp | 0.0448 | 0.0410 | 0.0933 | 0.0453 | 0.1236 | 0.1072 | 0.1495 | 713,776 | 259,000 | 10.18× | 0.214 |
| 32 | tiny-nn | 0.2507 | 0.0727 | 0.1096 | 0.0399 | 0.2109 | 0.1241 | 0.2619 | 127,649 | 151,699 | 4.57× | 0.094 |
| 64 | Dual-Backend-MLP | 0.2580 | — | — | — | — | 0.2989 | — | 248,016 | — | — | 0.133 |
| 64 | PyTorch | 0.4332 | 0.3883 | 1.1540 | 0.3359 | 2.0122 | 0.4569 | 1.9087 | 147,721 | 31,807 | 1.00× | 0.208 |
| 64 | PyTorch SGD | 0.2199 | 0.2225 | 1.3414 | 0.2468 | 2.2980 | 0.4712 | 1.8069 | 290,994 | 27,850 | 1.00× | 0.151 |
| 64 | noMlp | 0.0971 | 0.0432 | 0.1393 | 0.0502 | 0.3420 | 0.0692 | 0.2770 | 659,413 | 187,126 | 5.88× | 0.274 |
| 64 | tiny-nn | 0.1614 | 0.2314 | 0.2591 | 0.0931 | 0.4721 | 0.1097 | 0.4819 | 396,432 | 135,575 | 4.87× | 0.136 |
| 128 | Dual-Backend-MLP | 0.1393 | — | — | — | — | 0.1647 | — | 919,118 | — | — | 0.215 |
| 128 | PyTorch | 0.0944 | 0.1147 | 0.7136 | 0.1833 | 0.6492 | 0.1639 | 1.1189 | 1,355,932 | 197,161 | 1.00× | 0.306 |
| 128 | PyTorch SGD | 0.1178 | 0.1331 | 0.4454 | 0.1095 | 1.1479 | 0.1623 | 0.9235 | 1,086,956 | 111,504 | 1.00× | 0.249 |
| 128 | noMlp | 0.0245 | 0.0246 | 0.1227 | 0.0471 | 0.1586 | 0.0974 | 0.2949 | 5,228,758 | 807,102 | 4.09× | 0.393 |
| 128 | tiny-nn | 0.0862 | 0.0778 | 0.1208 | 0.0358 | 0.2407 | 0.1316 | 0.2999 | 1,484,781 | 531,773 | 4.77× | 0.220 |
| 256 | Dual-Backend-MLP | 0.2141 | — | — | — | — | 0.2617 | — | 1,195,815 | — | — | 0.379 |
| 256 | PyTorch | 0.1260 | 0.1260 | 0.4596 | 0.1929 | 1.0544 | 0.1861 | 0.8782 | 2,032,520 | 242,792 | 1.00× | 0.501 |
| 256 | PyTorch SGD | 0.1352 | 0.2635 | 0.5717 | 0.1137 | 0.8501 | 0.1575 | 0.9784 | 1,893,939 | 301,137 | 1.00× | 0.444 |
| 256 | noMlp | 0.0696 | 0.0287 | 0.1502 | 0.0164 | 0.1884 | 0.1903 | 0.3084 | 3,676,471 | 1,358,696 | 5.60× | 0.631 |
| 256 | tiny-nn | 0.2225 | 0.1615 | 0.2363 | 0.1044 | 0.4697 | 0.2114 | 0.4738 | 1,150,417 | 544,996 | 1.81× | 0.388 |
| 512 | Dual-Backend-MLP | 0.2314 | — | — | — | — | 0.1955 | — | 2,213,001 | — | — | 0.708 |
| 512 | PyTorch | 0.1116 | 0.1186 | 0.5796 | 0.2042 | 0.9687 | 0.3916 | 1.3269 | 4,587,156 | 528,541 | 1.00× | 0.892 |
| 512 | PyTorch SGD | 0.1188 | 0.1236 | 0.6420 | 0.1526 | 0.9718 | 0.2924 | 1.0453 | 4,310,345 | 526,870 | 1.00× | 0.835 |
| 512 | noMlp | 0.0817 | 0.0399 | 0.2048 | 0.0511 | 0.2394 | 0.0834 | 0.3215 | 6,267,136 | 2,138,752 | 4.05× | 1.108 |
| 512 | tiny-nn | 0.0696 | 0.2519 | 0.1331 | 0.1074 | 0.2796 | 0.2056 | 0.2979 | 7,352,941 | 1,831,502 | 3.48× | 0.724 |
| 1024 | Dual-Backend-MLP | 0.2413 | — | — | — | — | 0.2308 | — | 4,242,906 | — | — | 1.364 |
| 1024 | PyTorch | 0.2991 | 0.3420 | 0.6332 | 0.1522 | 1.0048 | 0.1881 | 1.0530 | 3,423,925 | 1,019,076 | 1.00× | 1.673 |
| 1024 | PyTorch SGD | 0.1096 | 0.5580 | 0.6233 | 0.0923 | 0.8909 | 0.1745 | 1.0042 | 9,345,794 | 1,149,384 | 1.00× | 1.616 |
| 1024 | noMlp | 0.1062 | 0.0635 | 0.3501 | 0.0213 | 0.4657 | 0.1392 | 0.5965 | 9,638,555 | 2,199,010 | 2.16× | 2.061 |
| 1024 | tiny-nn | 0.1362 | 0.0809 | 0.1372 | 0.0389 | 0.2714 | 0.1358 | 0.8294 | 7,517,031 | 3,773,585 | 3.28× | 1.396 |
| 2048 | Dual-Backend-MLP | 0.3253 | — | — | — | — | 0.4379 | — | 6,295,495 | — | — | 2.676 |
| 2048 | PyTorch | 0.0737 | 0.1034 | 0.4845 | 0.2113 | 0.8223 | 0.4437 | 1.0231 | 27,777,777 | 2,490,660 | 1.00× | 3.235 |
| 2048 | PyTorch SGD | 0.1660 | 0.0994 | 0.6932 | 0.1472 | 0.9614 | 0.2047 | 1.1569 | 12,336,161 | 2,130,209 | 1.00× | 3.179 |
| 2048 | noMlp | 0.1001 | 0.1106 | 0.6849 | 0.0327 | 0.8243 | 0.2400 | 0.8936 | 20,460,358 | 2,484,472 | 1.00× | 3.967 |
| 2048 | tiny-nn | 0.0922 | 0.1410 | 0.2273 | 0.0481 | 0.3308 | 0.1726 | 0.4923 | 22,222,222 | 6,191,951 | 2.91× | 2.739 |
| 4096 | Dual-Backend-MLP | 0.3021 | — | — | — | — | 0.4841 | — | 13,559,322 | — | — | 5.301 |
| 4096 | PyTorch | 0.2765 | 0.1321 | 0.5434 | 0.1467 | 0.9429 | 0.5041 | 1.2134 | 14,814,815 | 4,343,842 | 1.00× | 6.360 |
| 4096 | PyTorch SGD | 0.1361 | 0.1412 | 0.4250 | 0.1086 | 0.8489 | 0.3153 | 1.1304 | 30,089,329 | 4,825,090 | 1.00× | 6.304 |
| 4096 | noMlp | 0.1915 | 0.1820 | 1.3619 | 0.0512 | 1.5636 | 0.3979 | 1.8538 | 21,390,375 | 2,619,515 | 0.60× | 7.779 |
| 4096 | tiny-nn | 0.1245 | 0.2509 | 0.4946 | 0.0983 | 0.6634 | 0.4385 | 0.8120 | 32,887,975 | 6,174,030 | 1.28× | 5.427 |
| 8192 | Dual-Backend-MLP | 0.9103 | — | — | — | — | 1.4135 | — | 8,998,875 | — | — | 10.551 |
| 8192 | PyTorch | 0.3277 | 0.3195 | 0.8316 | 0.2732 | 1.2503 | 0.6994 | 1.5083 | 25,000,001 | 6,552,007 | 1.00× | 12.610 |
| 8192 | PyTorch SGD | 0.3011 | 0.3304 | 0.6564 | 0.1494 | 0.9194 | 0.5749 | 1.1834 | 27,210,885 | 8,909,926 | 1.00× | 12.554 |
| 8192 | noMlp | 0.3452 | 0.3673 | 2.7103 | 0.0154 | 3.0921 | 0.7085 | 3.5580 | 23,734,471 | 2,649,308 | 0.40× | 15.404 |
| 8192 | tiny-nn | 0.3451 | 0.3439 | 0.9554 | 0.0419 | 1.2913 | 0.5630 | 1.6741 | 23,738,872 | 6,344,171 | 0.71× | 10.802 |
| 16384 | Dual-Backend-MLP | 1.1418 | — | — | — | — | 1.4379 | — | 14,348,971 | — | — | 21.051 |
| 16384 | PyTorch | 0.5642 | 0.5956 | 1.1302 | 0.3123 | 1.5114 | 0.9984 | 2.1190 | 29,038,112 | 10,840,109 | 1.00× | 25.110 |
| 16384 | PyTorch SGD | 0.5879 | 0.5591 | 1.0308 | 0.1068 | 1.5060 | 1.0266 | 2.0520 | 27,870,011 | 10,879,034 | 1.00× | 25.054 |
| 16384 | noMlp | 0.6799 | 0.6851 | 5.3606 | 0.0676 | 6.0598 | 1.0958 | 6.7599 | 24,096,386 | 2,703,730 | 0.25× | 30.654 |
| 16384 | tiny-nn | 0.6758 | 0.6666 | 1.8350 | 0.1014 | 2.4963 | 1.2611 | 3.0941 | 24,242,424 | 6,563,429 | 0.60× | 21.552 |
| 32768 | Dual-Backend-MLP | 2.1033 | — | — | — | — | 2.6986 | — | 15,579,357 | — | — | 42.051 |
| 32768 | PyTorch | 1.0986 | 1.0319 | 1.8347 | 0.1978 | 2.8652 | 1.8992 | 3.9670 | 29,828,139 | 11,436,741 | 1.00× | 50.110 |
| 32768 | PyTorch SGD | 1.0885 | 1.0442 | 1.8504 | 0.1432 | 2.8355 | 2.1037 | 3.9139 | 30,103,482 | 11,556,519 | 1.00× | 50.054 |
| 32768 | noMlp | 1.3220 | 1.3300 | 10.5284 | 0.0803 | 11.8815 | 2.0519 | 13.3540 | 24,786,986 | 2,757,908 | 0.24× | 61.154 |
| 32768 | tiny-nn | 1.3227 | 1.3158 | 3.9045 | 0.1186 | 5.2142 | 2.0473 | 6.2917 | 24,773,794 | 6,284,367 | 0.54× | 43.052 |

### Small

| Batch | Track | Infer | Fwd | Bwd | Opt | Train | Infer E2E | Train E2E | Infer/s | Train/s | Train vs Torch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Dual-Backend-MLP | 0.2100 | — | — | — | — | 0.2530 | — | 4,761 | — | — | 0.207 |
| 1 | PyTorch | 0.1126 | 0.1630 | 0.7506 | 0.2977 | 1.0546 | 0.3717 | 1.1601 | 8,878 | 948 | 1.00× | 0.419 |
| 1 | PyTorch SGD | 0.3246 | 0.3072 | 0.8263 | 0.2198 | 1.7487 | 0.3855 | 1.4905 | 3,081 | 572 | 1.00× | 0.210 |
| 1 | noMlp | 0.0338 | 0.0338 | 0.0809 | 0.0254 | 0.1690 | 0.1804 | 0.3055 | 29,593 | 5,916 | 6.24× | 0.617 |
| 1 | tiny-nn | 0.1396 | 0.1527 | 0.2261 | 0.1148 | 0.4272 | 0.0961 | 0.6275 | 7,161 | 2,341 | 4.09× | 0.208 |
| 16 | Dual-Backend-MLP | 0.2488 | — | — | — | — | 0.1305 | — | 64,300 | — | — | 0.245 |
| 16 | PyTorch | 0.4639 | 0.3318 | 0.9553 | 0.1249 | 2.2149 | 0.1575 | 0.8183 | 34,492 | 7,224 | 1.00× | 0.464 |
| 16 | PyTorch SGD | 0.1516 | 0.0963 | 0.4279 | 0.1649 | 0.7055 | 0.3320 | 1.6768 | 105,574 | 22,678 | 1.00× | 0.255 |
| 16 | noMlp | 0.0584 | 0.0717 | 0.1280 | 0.0143 | 0.1464 | 0.0797 | 0.2130 | 274,123 | 109,266 | 15.13× | 0.673 |
| 16 | tiny-nn | 0.1393 | 0.0676 | 0.1126 | 0.0625 | 0.2150 | 0.1077 | 0.4817 | 114,890 | 74,405 | 3.28× | 0.247 |
| 32 | Dual-Backend-MLP | 0.2212 | — | — | — | — | 0.2525 | — | 144,676 | — | — | 0.286 |
| 32 | PyTorch | 0.3582 | 0.1147 | 0.7558 | 0.2562 | 0.9503 | 0.2028 | 0.9674 | 89,334 | 33,675 | 1.00× | 0.513 |
| 32 | PyTorch SGD | 0.4698 | 0.1513 | 0.6371 | 0.2029 | 1.4818 | 0.1852 | 1.0305 | 68,115 | 21,596 | 1.00× | 0.304 |
| 32 | noMlp | 0.0450 | 0.0356 | 0.0747 | 0.0358 | 0.1290 | 0.0763 | 0.1874 | 710,732 | 248,016 | 7.37× | 0.733 |
| 32 | tiny-nn | 0.1485 | 0.1485 | 0.2439 | 0.0851 | 0.4143 | 0.1899 | 0.4873 | 215,517 | 77,232 | 3.58× | 0.289 |
| 64 | Dual-Backend-MLP | 0.2803 | — | — | — | — | 0.3166 | — | 228,311 | — | — | 0.368 |
| 64 | PyTorch | 0.1236 | 0.3297 | 0.4824 | 0.2423 | 1.7592 | 0.1596 | 2.3298 | 517,598 | 36,380 | 1.00× | 0.610 |
| 64 | PyTorch SGD | 0.3697 | 0.3287 | 1.0723 | 0.2118 | 1.8125 | 0.4635 | 1.7952 | 173,100 | 35,311 | 1.00× | 0.401 |
| 64 | noMlp | 0.0400 | 0.0748 | 0.1391 | 0.0562 | 0.1587 | 0.1056 | 0.3052 | 1,601,281 | 403,226 | 11.08× | 0.852 |
| 64 | tiny-nn | 0.1567 | 0.1476 | 0.2212 | 0.0391 | 0.3021 | 0.1044 | 0.4766 | 408,497 | 211,864 | 6.00× | 0.373 |
| 128 | Dual-Backend-MLP | 0.2520 | — | — | — | — | 0.4170 | — | 508,001 | — | — | 0.532 |
| 128 | PyTorch | 0.2703 | 0.1220 | 0.5212 | 0.1516 | 0.9871 | 0.1757 | 1.1583 | 473,485 | 129,668 | 1.00× | 0.806 |
| 128 | PyTorch SGD | 0.3021 | 0.1321 | 0.7299 | 0.1884 | 1.5024 | 0.3806 | 1.3209 | 423,729 | 85,195 | 1.00× | 0.597 |
| 128 | noMlp | 0.0710 | 0.0744 | 0.1321 | 0.0492 | 0.2324 | 0.1054 | 0.3018 | 1,803,427 | 550,661 | 4.25× | 1.090 |
| 128 | tiny-nn | 0.0878 | 0.1139 | 0.1085 | 0.0266 | 0.3359 | 0.1233 | 0.2668 | 1,457,195 | 381,098 | 4.47× | 0.541 |
| 256 | Dual-Backend-MLP | 0.1476 | — | — | — | — | 0.1550 | — | 1,734,605 | — | — | 0.860 |
| 256 | PyTorch | 0.1159 | 0.1184 | 0.7670 | 0.2171 | 1.2687 | 0.4069 | 1.2823 | 2,208,724 | 201,776 | 1.00× | 1.196 |
| 256 | PyTorch SGD | 0.1074 | 0.1156 | 0.6521 | 0.1407 | 0.9441 | 0.1861 | 1.1364 | 2,383,790 | 271,150 | 1.00× | 0.987 |
| 256 | noMlp | 0.0644 | 0.0739 | 0.1495 | 0.0563 | 0.2599 | 0.1269 | 0.3361 | 3,972,195 | 984,979 | 4.88× | 1.567 |
| 256 | tiny-nn | 0.1569 | 0.1518 | 0.1621 | 0.0699 | 0.4457 | 0.2256 | 0.5405 | 1,631,321 | 574,424 | 2.12× | 0.877 |
| 512 | Dual-Backend-MLP | 0.2793 | — | — | — | — | 0.3230 | — | 1,832,971 | — | — | 1.517 |
| 512 | PyTorch | 0.1248 | 0.1946 | 0.7844 | 0.2171 | 1.0568 | 0.2499 | 1.1165 | 4,101,513 | 484,496 | 1.00× | 1.978 |
| 512 | PyTorch SGD | 0.1410 | 0.4229 | 1.1950 | 0.1761 | 1.8831 | 0.2076 | 1.9950 | 3,632,236 | 271,887 | 1.00× | 1.769 |
| 512 | noMlp | 0.0737 | 0.0819 | 0.2519 | 0.0573 | 0.3471 | 0.2034 | 0.4788 | 6,944,444 | 1,474,926 | 3.04× | 2.520 |
| 512 | tiny-nn | 0.1823 | 0.1775 | 0.2652 | 0.0942 | 0.4658 | 0.2425 | 0.9085 | 2,808,989 | 1,099,279 | 4.04× | 1.549 |
| 1024 | Dual-Backend-MLP | 0.2589 | — | — | — | — | 0.3343 | — | 3,954,523 | — | — | 2.829 |
| 1024 | PyTorch | 0.2120 | 0.1553 | 1.0157 | 0.2354 | 1.2114 | 0.4933 | 1.3361 | 4,830,918 | 845,309 | 1.00× | 3.540 |
| 1024 | PyTorch SGD | 0.3678 | 0.4465 | 1.2431 | 0.2526 | 2.3374 | 0.6704 | 2.4548 | 2,783,819 | 438,092 | 1.00× | 3.331 |
| 1024 | noMlp | 0.1382 | 0.1370 | 0.4628 | 0.0325 | 0.6162 | 0.3030 | 0.8190 | 7,407,408 | 1,661,733 | 1.97× | 4.426 |
| 1024 | tiny-nn | 0.1782 | 0.1823 | 0.3280 | 0.1097 | 0.4763 | 0.3114 | 0.6823 | 5,747,126 | 2,149,960 | 4.91× | 2.893 |
| 2048 | Dual-Backend-MLP | 0.5294 | — | — | — | — | 0.6932 | — | 3,868,472 | — | — | 5.454 |
| 2048 | PyTorch | 0.2976 | 0.3227 | 0.9503 | 0.3143 | 1.6978 | 0.5422 | 2.1555 | 6,881,720 | 1,206,273 | 1.00× | 6.665 |
| 2048 | PyTorch SGD | 0.4485 | 0.4120 | 0.7950 | 0.2560 | 2.5037 | 0.5102 | 1.5111 | 4,566,210 | 817,985 | 1.00× | 6.456 |
| 2048 | noMlp | 0.2365 | 0.2458 | 0.8899 | 0.0469 | 1.1489 | 0.3797 | 1.3412 | 8,658,009 | 1,782,531 | 1.48× | 8.239 |
| 2048 | tiny-nn | 0.1433 | 0.1434 | 0.3963 | 0.1034 | 0.5560 | 0.3682 | 0.8407 | 14,295,287 | 3,683,453 | 4.50× | 5.580 |
| 4096 | Dual-Backend-MLP | 1.2575 | — | — | — | — | 1.7644 | — | 3,257,329 | — | — | 10.704 |
| 4096 | PyTorch | 0.2775 | 0.2611 | 0.7638 | 0.2038 | 1.5565 | 0.5743 | 1.6255 | 14,760,148 | 2,631,525 | 1.00× | 12.915 |
| 4096 | PyTorch SGD | 0.2577 | 0.2608 | 0.7564 | 0.1178 | 1.0107 | 0.5616 | 1.4180 | 15,894,697 | 4,052,685 | 1.00× | 12.706 |
| 4096 | noMlp | 0.4547 | 0.4554 | 1.7292 | 0.0429 | 2.1985 | 0.7057 | 2.7545 | 9,009,009 | 1,863,065 | 0.71× | 15.864 |
| 4096 | tiny-nn | 0.3174 | 0.3185 | 0.7004 | 0.1012 | 1.0095 | 0.7759 | 1.5528 | 12,903,226 | 4,057,438 | 1.00× | 10.955 |
| 8192 | Dual-Backend-MLP | 1.6806 | — | — | — | — | 1.9870 | — | 4,874,519 | — | — | 21.204 |
| 8192 | PyTorch | 0.4956 | 0.5191 | 1.3527 | 0.3643 | 1.8884 | 1.1246 | 2.4836 | 16,528,926 | 4,337,954 | 1.00× | 25.415 |
| 8192 | PyTorch SGD | 0.5489 | 0.4729 | 1.2285 | 0.1975 | 1.4326 | 0.9675 | 2.0380 | 14,925,373 | 5,718,370 | 1.00× | 25.206 |
| 8192 | noMlp | 0.9000 | 0.8977 | 3.4222 | 0.0644 | 4.3384 | 1.4600 | 5.1979 | 9,102,546 | 1,888,254 | 0.44× | 31.114 |
| 8192 | tiny-nn | 0.6410 | 0.6307 | 1.3210 | 0.0950 | 1.9630 | 1.2017 | 2.6609 | 12,779,553 | 4,173,187 | 0.73× | 21.705 |
| 16384 | Dual-Backend-MLP | 4.4789 | — | — | — | — | 4.8319 | — | 3,658,057 | — | — | 42.204 |
| 16384 | PyTorch | 0.9564 | 0.9418 | 2.0705 | 0.3717 | 2.7822 | 1.6421 | 3.8440 | 17,130,621 | 5,888,848 | 1.00× | 50.415 |
| 16384 | PyTorch SGD | 0.9226 | 0.9349 | 1.9794 | 0.2079 | 2.9379 | 2.0514 | 4.6879 | 17,758,047 | 5,576,856 | 1.00× | 50.206 |
| 16384 | noMlp | 1.7561 | 1.7910 | 6.7912 | 0.1270 | 8.5965 | 2.8001 | 9.9984 | 9,329,956 | 1,905,896 | 0.32× | 61.614 |
| 16384 | tiny-nn | 1.2493 | 1.2564 | 2.8867 | 0.1239 | 4.0643 | 2.4873 | 6.2368 | 13,114,754 | 4,031,242 | 0.72× | 43.205 |
| 32768 | Dual-Backend-MLP | 5.8212 | — | — | — | — | 8.6940 | — | 5,629,033 | — | — | 84.204 |
| 32768 | PyTorch | 2.2938 | 2.3634 | 4.6131 | 0.5868 | 6.5761 | 5.0412 | 9.1708 | 14,285,714 | 4,982,871 | 1.00× | 100.415 |
| 32768 | PyTorch SGD | 1.8524 | 1.8063 | 3.9485 | 0.1833 | 5.4753 | 3.7911 | 8.1654 | 17,689,331 | 5,984,664 | 1.00× | 100.206 |
| 32768 | noMlp | 3.4905 | 3.5079 | 13.4646 | 0.1055 | 16.9748 | 5.2240 | 20.5040 | 9,387,864 | 1,930,385 | 0.39× | 122.614 |
| 32768 | tiny-nn | 2.5426 | 2.5467 | 5.6504 | 0.1312 | 8.2523 | 4.7629 | 10.7888 | 12,887,636 | 3,970,793 | 0.66× | 86.205 |

### Medium

| Batch | Track | Infer | Fwd | Bwd | Opt | Train | Infer E2E | Train E2E | Infer/s | Train/s | Train vs Torch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Dual-Backend-MLP | 0.3132 | — | — | — | — | 0.4069 | — | 3,193 | — | — | 4.097 |
| 1 | PyTorch | 0.3318 | 0.5900 | 1.3865 | 0.5028 | 2.8433 | 0.4641 | 2.5766 | 3,014 | 352 | 1.00× | 8.883 |
| 1 | PyTorch SGD | 0.3287 | 0.3747 | 1.0044 | 0.2061 | 2.2579 | 0.4119 | 1.9272 | 3,042 | 443 | 1.00× | 4.791 |
| 1 | noMlp | 0.1157 | 0.1157 | 0.1516 | 0.2130 | 0.5089 | 0.1653 | 0.5236 | 8,642 | 1,965 | 5.59× | 12.273 |
| 1 | tiny-nn | 0.1647 | 0.1959 | 0.2365 | 0.0983 | 0.5110 | 0.2129 | 0.5694 | 6,070 | 1,957 | 4.42× | 4.100 |
| 16 | Dual-Backend-MLP | 0.2225 | — | — | — | — | 0.3576 | — | 71,922 | — | — | 4.276 |
| 16 | PyTorch | 0.2397 | 0.3305 | 1.1080 | 0.4270 | 2.0357 | 0.4256 | 2.5050 | 66,738 | 7,860 | 1.00× | 9.075 |
| 16 | PyTorch SGD | 0.3337 | 0.3635 | 1.0230 | 0.2168 | 1.9210 | 0.4132 | 1.7314 | 47,948 | 8,329 | 1.00× | 4.983 |
| 16 | tiny-nn | 0.0819 | 0.0809 | 0.1249 | 0.0850 | 0.2683 | 0.1720 | 0.3929 | 195,313 | 59,637 | 7.16× | 4.279 |
| 32 | Dual-Backend-MLP | 0.3973 | — | — | — | — | 0.4604 | — | 80,541 | — | — | 4.466 |
| 32 | PyTorch | 0.3616 | 0.3491 | 1.0077 | 0.3573 | 1.8412 | 0.2720 | 2.1438 | 88,496 | 17,380 | 1.00× | 9.281 |
| 32 | PyTorch SGD | 0.3387 | 0.3553 | 0.9863 | 0.1986 | 2.2405 | 0.4564 | 1.8479 | 94,473 | 14,282 | 1.00× | 5.189 |
| 32 | noMlp | 0.1075 | 0.1073 | 0.3121 | 0.2202 | 0.6193 | 0.2072 | 0.7635 | 297,619 | 51,672 | 2.97× | 12.737 |
| 32 | tiny-nn | 0.2061 | 0.1820 | 0.2499 | 0.0891 | 0.4730 | 0.3856 | 0.5523 | 155,279 | 67,659 | 4.74× | 4.471 |
| 64 | Dual-Backend-MLP | 0.4794 | — | — | — | — | 0.5106 | — | 133,502 | — | — | 4.848 |
| 64 | PyTorch | 0.1362 | 0.1679 | 0.9730 | 0.2724 | 1.7139 | 0.4720 | 1.8090 | 469,925 | 37,342 | 1.00× | 9.693 |
| 64 | PyTorch SGD | 0.3154 | 0.1366 | 0.9629 | 0.2099 | 1.2479 | 0.4844 | 1.8156 | 202,922 | 51,287 | 1.00× | 5.602 |
| 64 | noMlp | 0.1717 | 0.1730 | 0.4687 | 0.2263 | 0.8489 | 0.3379 | 1.0411 | 372,648 | 75,392 | 2.02× | 13.215 |
| 64 | tiny-nn | 0.2098 | 0.2314 | 0.3031 | 0.0952 | 0.5356 | 0.2639 | 0.5902 | 305,018 | 119,503 | 2.33× | 4.853 |
| 128 | Dual-Backend-MLP | 1.0107 | — | — | — | — | 1.0537 | — | 126,646 | — | — | 5.610 |
| 128 | PyTorch | 0.3233 | 0.1403 | 0.4434 | 0.2580 | 1.7521 | 0.2820 | 1.0673 | 395,922 | 73,057 | 1.00× | 10.519 |
| 128 | PyTorch SGD | 0.3075 | 0.5039 | 1.0127 | 0.1535 | 1.5664 | 0.2843 | 2.1879 | 416,233 | 81,714 | 1.00× | 6.427 |
| 128 | noMlp | 0.2949 | 0.3052 | 0.8858 | 0.2396 | 1.3906 | 0.6128 | 1.5685 | 434,028 | 92,047 | 1.26× | 14.173 |
| 128 | tiny-nn | 0.1662 | 0.1731 | 0.2079 | 0.0778 | 0.5018 | 0.2467 | 0.4969 | 770,119 | 255,102 | 3.12× | 5.618 |
| 256 | Dual-Backend-MLP | 1.3158 | — | — | — | — | 1.2846 | — | 194,562 | — | — | 7.136 |
| 256 | PyTorch | 0.3121 | 0.3901 | 0.8468 | 0.3062 | 1.7571 | 0.5776 | 1.6650 | 820,176 | 145,696 | 1.00× | 12.169 |
| 256 | PyTorch SGD | 0.4352 | 0.2007 | 0.5978 | 0.1617 | 0.8957 | 0.3839 | 1.5586 | 588,235 | 285,806 | 1.00× | 8.077 |
| 256 | noMlp | 0.5509 | 0.5325 | 1.6292 | 0.2232 | 2.3777 | 0.7572 | 2.6450 | 464,684 | 107,666 | 0.74× | 16.088 |
| 256 | tiny-nn | 0.1853 | 0.2038 | 0.3635 | 0.0797 | 0.6390 | 0.3640 | 0.9349 | 1,381,216 | 400,641 | 1.40× | 7.149 |
| 512 | Dual-Backend-MLP | 1.8982 | — | — | — | — | 2.2192 | — | 269,724 | — | — | 10.187 |
| 512 | PyTorch | 0.3995 | 0.3556 | 1.1284 | 0.4680 | 2.4218 | 0.9781 | 3.2186 | 1,281,743 | 211,416 | 1.00× | 15.470 |
| 512 | PyTorch SGD | 0.2546 | 0.3389 | 0.8581 | 0.1648 | 1.3525 | 0.5552 | 1.9948 | 2,010,808 | 378,546 | 1.00× | 11.378 |
| 512 | noMlp | 1.5350 | 1.3005 | 5.0637 | 0.2507 | 6.6068 | 1.5073 | 5.9854 | 333,556 | 77,495 | 0.37× | 19.918 |
| 512 | tiny-nn | 0.2929 | 0.2888 | 0.5875 | 0.1166 | 0.8897 | 0.9050 | 1.6181 | 1,748,252 | 575,457 | 1.52× | 10.209 |
| 1024 | Dual-Backend-MLP | 4.1932 | — | — | — | — | 4.5540 | — | 244,202 | — | — | 16.288 |
| 1024 | PyTorch | 0.4557 | 0.4556 | 1.4039 | 0.4689 | 2.1309 | 1.2306 | 3.4784 | 2,247,191 | 480,538 | 1.00× | 23.009 |
| 1024 | PyTorch SGD | 0.4239 | 0.4557 | 1.1950 | 0.1987 | 1.4500 | 1.0737 | 2.5463 | 2,415,641 | 706,215 | 1.00× | 17.979 |
| 1024 | noMlp | 3.5615 | 2.0603 | 7.3830 | 0.2529 | 9.8428 | 2.8993 | 10.9546 | 287,522 | 104,036 | 0.22× | 27.578 |
| 1024 | tiny-nn | 0.4710 | 0.4690 | 0.9458 | 0.0891 | 1.4384 | 1.0492 | 2.2000 | 2,173,913 | 711,918 | 1.01× | 16.330 |
| 2048 | Dual-Backend-MLP | 7.1752 | — | — | — | — | 8.6827 | — | 285,429 | — | — | 28.491 |
| 2048 | PyTorch | 0.8049 | 0.8305 | 2.1453 | 0.4291 | 2.8744 | 2.0360 | 4.7185 | 2,544,529 | 712,504 | 1.00× | 35.962 |
| 2048 | PyTorch SGD | 0.8058 | 0.8212 | 2.1955 | 0.2406 | 3.1427 | 1.9939 | 4.5376 | 2,541,599 | 651,678 | 1.00× | 31.058 |
| 2048 | noMlp | 6.9447 | 4.5138 | 14.6524 | 0.2669 | 19.4918 | 6.2512 | 21.0439 | 294,900 | 105,070 | 0.15× | 42.899 |
| 2048 | tiny-nn | 0.9134 | 0.9359 | 1.7490 | 0.1126 | 2.7638 | 2.9153 | 4.9072 | 2,242,153 | 741,015 | 1.14× | 28.572 |
| 4096 | Dual-Backend-MLP | 13.2574 | — | — | — | — | 16.6137 | — | 308,959 | — | — | 52.897 |
| 4096 | PyTorch | 1.5442 | 1.5749 | 3.8113 | 0.4495 | 5.6033 | 4.6450 | 8.4096 | 2,652,520 | 730,994 | 1.00× | 61.899 |
| 4096 | PyTorch SGD | 1.6208 | 1.7459 | 4.9009 | 0.4263 | 6.3426 | 5.3991 | 9.8705 | 2,527,147 | 645,796 | 1.00× | 57.120 |
| 4096 | noMlp | 10.1274 | 10.4387 | 34.2405 | 0.2621 | 45.0529 | 13.9586 | 48.6245 | 404,449 | 90,915 | 0.12× | 73.539 |
| 4096 | tiny-nn | 1.8186 | 1.8247 | 3.3188 | 0.0952 | 6.5626 | 5.7436 | 9.5371 | 2,252,332 | 624,147 | 0.97× | 53.057 |
| 8192 | Dual-Backend-MLP | 29.0806 | — | — | — | — | 34.7421 | — | 281,700 | — | — | 101.710 |
| 8192 | PyTorch | 2.9809 | 2.9478 | 8.2737 | 0.6738 | 11.1176 | 9.1116 | 15.2501 | 2,748,196 | 736,852 | 1.00× | 114.493 |
| 8192 | PyTorch SGD | 3.2113 | 3.0536 | 8.3186 | 0.3512 | 13.3775 | 8.1524 | 15.8464 | 2,551,020 | 612,370 | 1.00× | 110.401 |
| 8192 | noMlp | 16.0348 | 16.1249 | 55.3533 | 0.2560 | 72.5504 | 27.0742 | 77.7530 | 510,888 | 112,915 | 0.15× | 134.820 |
| 8192 | tiny-nn | 3.3286 | 4.1677 | 8.2442 | 0.1124 | 14.5828 | 7.3436 | 15.7877 | 2,461,065 | 561,758 | 0.92× | 102.025 |
| 16384 | Dual-Backend-MLP | 47.1061 | — | — | — | — | 57.9462 | — | 347,810 | — | — | 199.335 |
| 16384 | PyTorch | 5.8449 | 6.3058 | 18.1583 | 0.5283 | 23.0380 | 15.9432 | 32.7729 | 2,803,130 | 711,174 | 1.00× | 222.118 |
| 16384 | PyTorch SGD | 5.7692 | 5.6279 | 16.4157 | 0.3417 | 23.1822 | 13.6580 | 31.7425 | 2,839,901 | 706,748 | 1.00× | 218.026 |
| 16384 | noMlp | 33.4418 | 31.9140 | 120.0609 | 0.2703 | 140.2348 | 45.9573 | 183.0551 | 489,926 | 116,833 | 0.16× | 257.383 |
| 16384 | tiny-nn | 7.1014 | 7.0728 | 18.0590 | 0.1676 | 25.0214 | 15.8154 | 36.2375 | 2,307,138 | 654,798 | 0.93× | 199.963 |

### Large

| Batch | Track | Infer | Fwd | Bwd | Opt | Train | Infer E2E | Train E2E | Infer/s | Train/s | Train vs Torch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Dual-Backend-MLP | 1.2360 | — | — | — | — | 1.2210 | — | 809 | — | — | 56.061 |
| 1 | PyTorch | 0.3256 | 0.3113 | 0.9155 | 2.1617 | 3.5113 | 0.4104 | 4.0040 | 3,071 | 285 | 1.00× | 112.124 |
| 1 | PyTorch SGD | 0.3418 | 0.3400 | 0.8702 | 0.9636 | 2.0562 | 0.3840 | 2.4638 | 2,925 | 486 | 1.00× | 56.086 |
| 1 | noMlp | 0.7424 | 0.7188 | 1.0064 | 3.3383 | 5.7590 | 0.5970 | 5.5372 | 1,347 | 174 | 0.61× | 696.070 |
| 1 | tiny-nn | 0.2939 | 0.2989 | 0.6049 | 0.8346 | 1.7306 | 0.3265 | 1.7563 | 3,403 | 578 | 1.19× | 56.080 |
| 16 | Dual-Backend-MLP | 1.4470 | — | — | — | — | 1.7307 | — | 11,058 | — | — | 56.705 |
| 16 | PyTorch SGD | 0.3738 | 0.3766 | 1.0947 | 0.9666 | 2.2537 | 0.4771 | 2.5885 | 42,808 | 7,100 | 1.00× | 56.848 |
| 16 | tiny-nn | 0.3635 | 0.3737 | 0.8059 | 0.8434 | 2.0306 | 0.4495 | 2.5986 | 44,014 | 7,879 | 1.11× | 56.754 |
| 32 | Dual-Backend-MLP | 1.9640 | — | — | — | — | 2.2403 | — | 16,293 | — | — | 57.393 |
| 32 | PyTorch SGD | 0.5274 | 0.5181 | 1.0076 | 0.9697 | 2.2999 | 0.6554 | 3.1161 | 60,680 | 13,914 | 1.00× | 57.660 |
| 32 | tiny-nn | 0.4912 | 0.4946 | 0.8038 | 0.8445 | 2.1565 | 0.6290 | 2.3141 | 65,147 | 14,839 | 1.07× | 57.473 |
| 64 | Dual-Backend-MLP | 3.7038 | — | — | — | — | 3.7713 | — | 17,280 | — | — | 58.768 |
| 64 | PyTorch SGD | 0.7393 | 0.7383 | 1.2595 | 0.9438 | 2.8129 | 1.0610 | 3.3628 | 86,565 | 22,752 | 1.00× | 59.285 |
| 64 | tiny-nn | 0.7352 | 0.7485 | 0.8540 | 0.8438 | 2.4983 | 0.8872 | 2.4859 | 87,047 | 25,618 | 1.13× | 58.910 |
| 128 | Dual-Backend-MLP | 5.4725 | — | — | — | — | 5.5237 | — | 23,390 | — | — | 61.518 |
| 128 | PyTorch SGD | 0.7680 | 0.7782 | 1.4418 | 0.9093 | 2.9481 | 1.0268 | 3.3275 | 166,667 | 43,418 | 1.00× | 62.535 |
| 128 | tiny-nn | 0.8129 | 0.8069 | 1.2718 | 0.8591 | 2.8938 | 1.0227 | 3.2928 | 157,462 | 44,232 | 1.02× | 61.785 |
| 256 | Dual-Backend-MLP | 10.9220 | — | — | — | — | 11.4626 | — | 23,439 | — | — | 67.018 |
| 256 | PyTorch SGD | 1.1848 | 1.2336 | 2.5334 | 0.9564 | 4.4769 | 1.7033 | 5.1638 | 216,076 | 57,182 | 1.00× | 69.035 |
| 256 | tiny-nn | 1.2554 | 1.3210 | 2.3214 | 0.8499 | 4.8607 | 1.6078 | 4.7901 | 203,920 | 52,667 | 0.92× | 67.535 |
| 512 | Dual-Backend-MLP | 20.8855 | — | — | — | — | 19.5340 | — | 24,515 | — | — | 78.018 |
| 512 | PyTorch SGD | 2.2170 | 2.3235 | 5.0534 | 1.0412 | 8.4081 | 3.3399 | 9.4481 | 230,947 | 60,894 | 1.00× | 82.035 |
| 512 | tiny-nn | 2.2815 | 2.4535 | 4.7821 | 0.8762 | 8.0822 | 3.7803 | 9.4791 | 224,417 | 63,349 | 1.04× | 79.035 |
| 1024 | Dual-Backend-MLP | 39.8264 | — | — | — | — | 41.0187 | — | 25,712 | — | — | 100.018 |
| 1024 | PyTorch SGD | 4.9254 | 4.8701 | 9.3727 | 0.9870 | 14.7005 | 5.5417 | 15.2437 | 207,900 | 69,657 | 1.00× | 108.035 |
| 1024 | tiny-nn | 5.0391 | 5.1436 | 8.8607 | 0.8745 | 14.8879 | 6.6720 | 16.3214 | 203,211 | 68,781 | 0.99× | 102.035 |
| 2048 | Dual-Backend-MLP | 74.1253 | — | — | — | — | 81.4398 | — | 27,629 | — | — | 144.018 |
| 2048 | PyTorch | 10.6678 | 9.2088 | 16.9902 | 2.2026 | 28.9679 | 10.3095 | 31.1372 | 191,979 | 70,699 | 1.00× | 216.073 |
| 2048 | PyTorch SGD | 9.8662 | 8.8596 | 16.5796 | 1.0076 | 27.7248 | 11.6391 | 30.5926 | 207,577 | 73,869 | 1.00× | 160.035 |
| 2048 | noMlp | 57.7526 | 56.3323 | 177.1366 | 3.1468 | 239.3916 | 59.3871 | 244.0156 | 35,462 | 8,555 | 0.12× | 696.070 |
| 2048 | tiny-nn | 11.0193 | 9.5659 | 16.8612 | 0.8735 | 28.7744 | 11.9527 | 31.2510 | 185,856 | 71,174 | 0.96× | 148.035 |
| 4096 | Dual-Backend-MLP | 154.8114 | — | — | — | — | 150.9960 | — | 26,458 | — | — | 232.018 |
| 4096 | PyTorch | 34.4228 | 18.1996 | 36.6070 | 2.7996 | 54.3918 | 35.7181 | 69.1485 | 118,991 | 75,305 | 1.00× | 320.073 |
| 4096 | PyTorch SGD | 19.7509 | 19.5154 | 35.0976 | 1.0783 | 57.0010 | 41.9381 | 63.4128 | 207,383 | 71,858 | 1.00× | 264.035 |
| 4096 | noMlp | 115.1968 | 104.5975 | 353.8074 | 3.1683 | 473.1626 | 120.3247 | 484.7041 | 35,557 | 8,657 | 0.11× | 696.070 |
| 4096 | tiny-nn | 19.1488 | 21.2378 | 37.0176 | 0.8827 | 60.1549 | 39.7309 | 81.9483 | 213,904 | 68,091 | 0.95× | 240.035 |
| 8192 | Dual-Backend-MLP | 306.0304 | — | — | — | — | 313.5472 | — | 26,769 | — | — | 408.018 |
| 8192 | PyTorch | 75.7596 | 72.2565 | 79.7164 | 2.3112 | 135.4721 | 82.8961 | 162.3160 | 108,131 | 60,470 | 1.00× | 528.073 |
| 8192 | PyTorch SGD | 76.5471 | 36.7575 | 78.2664 | 1.0886 | 131.3186 | 80.5085 | 161.0150 | 107,019 | 62,383 | 1.00× | 472.035 |
| 8192 | noMlp | 228.5445 | 227.6891 | 701.3714 | 3.1314 | 948.3008 | 239.2874 | 957.4185 | 35,844 | 8,639 | 0.14× | 696.070 |
| 8192 | tiny-nn | 79.9621 | 78.6831 | 76.2665 | 0.8817 | 134.9671 | 93.3504 | 139.5131 | 102,449 | 60,696 | 0.97× | 424.035 |

### Uniform64

| Batch | Track | Infer | Fwd | Bwd | Opt | Train | Infer E2E | Train E2E | Infer/s | Train/s | Train vs Torch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Dual-Backend-MLP | 0.1219 | — | — | — | — | 0.1342 | — | 8,206 | — | — | 0.049 |
| 1 | PyTorch | 0.1925 | 0.2079 | 0.7598 | 0.7148 | 1.1315 | 0.1726 | 1.3784 | 5,194 | 884 | 1.00× | 0.107 |
| 1 | PyTorch SGD | 0.1382 | 0.1758 | 0.6881 | 0.1679 | 0.8562 | 0.1719 | 1.4635 | 7,234 | 1,168 | 1.00× | 0.054 |
| 1 | noMlp | 0.0428 | 0.0461 | 0.0809 | 0.0205 | 0.1466 | 0.0609 | 0.1572 | 23,356 | 6,823 | 7.72× | 0.145 |
| 1 | tiny-nn | 0.0860 | 0.0983 | 0.1024 | 0.0573 | 0.2591 | 0.1246 | 0.2517 | 11,626 | 3,860 | 3.30× | 0.049 |
| 16 | Dual-Backend-MLP | 0.1365 | — | — | — | — | 0.1268 | — | 117,206 | — | — | 0.067 |
| 16 | PyTorch | 0.1393 | 0.1260 | 0.5869 | 0.2302 | 1.2769 | 0.1580 | 1.1555 | 114,890 | 12,530 | 1.00× | 0.126 |
| 16 | PyTorch SGD | 0.1124 | 0.1363 | 0.4968 | 0.1372 | 0.9883 | 0.1536 | 1.3770 | 142,410 | 16,190 | 1.00× | 0.073 |
| 16 | noMlp | 0.0266 | 0.0246 | 0.0690 | 0.0185 | 0.1211 | 0.0559 | 0.1630 | 600,962 | 132,100 | 10.54× | 0.173 |
| 16 | tiny-nn | 0.0940 | 0.0912 | 0.1239 | 0.0433 | 0.2786 | 0.0925 | 0.2447 | 170,126 | 57,438 | 3.55× | 0.068 |
| 32 | Dual-Backend-MLP | 0.1311 | — | — | — | — | 0.1506 | — | 244,141 | — | — | 0.086 |
| 32 | PyTorch | 0.1577 | 0.1792 | 0.9390 | 0.2765 | 1.5421 | 0.2290 | 1.1702 | 202,922 | 20,750 | 1.00× | 0.149 |
| 32 | PyTorch SGD | 0.1145 | 0.1413 | 0.7916 | 0.1700 | 1.3210 | 0.1792 | 1.3336 | 279,486 | 24,225 | 1.00× | 0.097 |
| 32 | noMlp | 0.0389 | 0.0380 | 0.0686 | 0.0276 | 0.1236 | 0.0588 | 0.1717 | 822,368 | 258,933 | 12.48× | 0.203 |
| 32 | tiny-nn | 0.0676 | 0.0675 | 0.1004 | 0.0512 | 0.2102 | 0.1064 | 0.2259 | 473,485 | 152,253 | 6.29× | 0.089 |
| 64 | Dual-Backend-MLP | 0.1352 | — | — | — | — | 0.1582 | — | 473,485 | — | — | 0.126 |
| 64 | PyTorch | 0.1229 | 0.2040 | 0.6115 | 0.2908 | 2.8570 | 0.2906 | 1.8111 | 520,833 | 22,401 | 1.00× | 0.196 |
| 64 | PyTorch SGD | 0.1288 | 0.1416 | 0.8438 | 0.2161 | 1.1110 | 0.1850 | 1.3058 | 496,771 | 57,604 | 1.00× | 0.144 |
| 64 | noMlp | 0.0378 | 0.0399 | 0.0831 | 0.0268 | 0.1321 | 0.0635 | 0.1537 | 1,692,047 | 484,496 | 21.63× | 0.264 |
| 64 | tiny-nn | 0.0840 | 0.0614 | 0.0922 | 0.0448 | 0.1877 | 0.0896 | 0.2161 | 762,195 | 340,890 | 5.92× | 0.130 |
| 128 | Dual-Backend-MLP | 0.1027 | — | — | — | — | 0.1308 | — | 1,246,106 | — | — | 0.204 |
| 128 | PyTorch | 0.1167 | 0.1997 | 0.5478 | 0.2345 | 1.0374 | 0.3553 | 1.3960 | 1,096,491 | 123,381 | 1.00× | 0.290 |
| 128 | PyTorch SGD | 0.1177 | 0.1393 | 0.4874 | 0.1116 | 0.9501 | 0.1561 | 0.9038 | 1,087,548 | 134,721 | 1.00× | 0.237 |
| 128 | noMlp | 0.0348 | 0.0266 | 0.0881 | 0.0174 | 0.1380 | 0.0736 | 0.2214 | 3,683,241 | 927,859 | 7.52× | 0.385 |
| 128 | tiny-nn | 0.0934 | 0.0901 | 0.1004 | 0.0461 | 0.2489 | 0.1086 | 0.2252 | 1,369,863 | 514,271 | 3.82× | 0.212 |
| 256 | Dual-Backend-MLP | 0.1126 | — | — | — | — | 0.1486 | — | 2,274,019 | — | — | 0.360 |
| 256 | PyTorch | 0.1096 | 0.1495 | 0.5663 | 0.3328 | 1.0742 | 0.1830 | 1.6347 | 2,336,449 | 238,322 | 1.00× | 0.478 |
| 256 | PyTorch SGD | 0.2714 | 0.1465 | 0.5580 | 0.1505 | 0.7370 | 0.1717 | 1.2175 | 943,174 | 347,358 | 1.00× | 0.425 |
| 256 | noMlp | 0.0430 | 0.0379 | 0.1372 | 0.0328 | 0.1864 | 0.1070 | 0.2476 | 5,952,381 | 1,373,626 | 5.76× | 0.627 |
| 256 | tiny-nn | 0.0738 | 0.0915 | 0.1073 | 0.0542 | 0.2037 | 0.0857 | 0.2932 | 3,469,211 | 1,256,676 | 3.62× | 0.376 |
| 512 | Dual-Backend-MLP | 0.1658 | — | — | — | — | 0.1671 | — | 3,088,207 | — | — | 0.672 |
| 512 | PyTorch | 0.1334 | 0.1372 | 0.6582 | 0.1690 | 0.9687 | 0.1750 | 1.1016 | 3,837,851 | 528,541 | 1.00× | 0.853 |
| 512 | PyTorch SGD | 0.1281 | 0.1556 | 0.7209 | 0.1588 | 1.2380 | 0.1827 | 1.3724 | 3,996,004 | 413,565 | 1.00× | 0.800 |
| 512 | noMlp | 0.0399 | 0.0369 | 0.1812 | 0.0361 | 0.2171 | 0.1019 | 0.3137 | 12,820,513 | 2,358,491 | 4.46× | 1.112 |
| 512 | tiny-nn | 0.0802 | 0.0727 | 0.1464 | 0.0358 | 0.2323 | 0.1160 | 0.2869 | 6,387,226 | 2,203,857 | 5.33× | 0.704 |
| 1024 | Dual-Backend-MLP | 0.1372 | — | — | — | — | 0.1883 | — | 7,466,169 | — | — | 1.297 |
| 1024 | PyTorch | 0.1311 | 0.1577 | 0.9591 | 0.3082 | 1.3815 | 0.1907 | 1.9117 | 7,812,500 | 741,221 | 1.00× | 1.603 |
| 1024 | PyTorch SGD | 0.1239 | 0.1436 | 0.6441 | 0.2058 | 1.1716 | 0.2027 | 1.9967 | 8,264,463 | 874,030 | 1.00× | 1.550 |
| 1024 | noMlp | 0.0594 | 0.0829 | 0.3430 | 0.0194 | 0.4134 | 0.1192 | 0.5215 | 17,241,379 | 2,476,972 | 3.34× | 2.080 |
| 1024 | tiny-nn | 0.0707 | 0.0894 | 0.1597 | 0.0359 | 0.2365 | 0.1063 | 0.3277 | 14,492,753 | 4,329,004 | 4.95× | 1.360 |
| 2048 | Dual-Backend-MLP | 0.1560 | — | — | — | — | 0.3116 | — | 13,125,513 | — | — | 2.547 |
| 2048 | PyTorch | 0.1280 | 0.1548 | 0.7813 | 0.2970 | 1.1715 | 0.2869 | 2.0371 | 15,999,999 | 1,748,252 | 1.00× | 3.103 |
| 2048 | PyTorch SGD | 0.1129 | 0.1188 | 0.4468 | 0.1468 | 0.7721 | 0.2092 | 1.7544 | 18,145,733 | 2,652,410 | 1.00× | 3.050 |
| 2048 | noMlp | 0.1014 | 0.1044 | 0.6441 | 0.0233 | 0.7504 | 0.1945 | 0.9319 | 20,202,021 | 2,729,095 | 1.56× | 4.018 |
| 2048 | tiny-nn | 0.0963 | 0.1044 | 0.2066 | 0.0492 | 0.3359 | 0.1844 | 0.4680 | 21,276,595 | 6,097,561 | 2.30× | 2.673 |
| 4096 | Dual-Backend-MLP | 0.5857 | — | — | — | — | 0.4831 | — | 6,993,007 | — | — | 5.047 |
| 4096 | PyTorch | 0.1423 | 0.2007 | 0.7570 | 0.1956 | 0.9328 | 0.3433 | 1.3236 | 28,776,979 | 4,391,231 | 1.00× | 6.103 |
| 4096 | PyTorch SGD | 0.2181 | 0.1475 | 0.5959 | 0.1556 | 1.1019 | 0.4037 | 2.0221 | 18,779,342 | 3,717,148 | 1.00× | 6.050 |
| 4096 | noMlp | 0.2007 | 0.1894 | 1.2749 | 0.0430 | 1.4857 | 0.3719 | 1.7993 | 20,408,164 | 2,756,898 | 0.63× | 7.893 |
| 4096 | tiny-nn | 0.1280 | 0.1311 | 0.4772 | 0.0338 | 0.6257 | 0.3049 | 0.8570 | 31,999,998 | 6,546,645 | 1.76× | 5.298 |
| 8192 | Dual-Backend-MLP | 1.1061 | — | — | — | — | 1.6807 | — | 7,406,122 | — | — | 10.047 |
| 8192 | PyTorch | 0.2908 | 0.3052 | 0.6410 | 0.1413 | 1.6140 | 0.5292 | 1.6931 | 28,169,013 | 5,075,538 | 1.00× | 12.103 |
| 8192 | PyTorch SGD | 0.3113 | 0.2907 | 1.0575 | 0.1966 | 1.4583 | 0.6603 | 2.6002 | 26,315,791 | 5,617,608 | 1.00× | 12.050 |
| 8192 | noMlp | 0.3482 | 0.3523 | 2.5241 | 0.0500 | 2.9041 | 0.6496 | 3.7093 | 23,529,412 | 2,820,875 | 0.56× | 15.643 |
| 8192 | tiny-nn | 0.3144 | 0.3185 | 0.9421 | 0.0644 | 1.2872 | 0.5791 | 1.6659 | 26,058,631 | 6,364,359 | 1.13× | 10.548 |
| 16384 | Dual-Backend-MLP | 1.5340 | — | — | — | — | 2.2739 | — | 10,680,908 | — | — | 20.047 |
| 16384 | PyTorch | 0.5487 | 0.5540 | 1.0299 | 0.1791 | 1.5063 | 0.9899 | 2.2539 | 29,861,191 | 10,876,954 | 1.00× | 24.103 |
| 16384 | PyTorch SGD | 0.5457 | 0.5530 | 1.0926 | 0.1833 | 1.6159 | 1.1763 | 2.8495 | 30,025,803 | 10,139,417 | 1.00× | 24.050 |
| 16384 | noMlp | 0.6728 | 0.6820 | 5.2439 | 0.0481 | 6.0037 | 1.0825 | 6.4601 | 24,353,120 | 2,728,978 | 0.25× | 31.143 |
| 16384 | tiny-nn | 0.6502 | 0.6554 | 2.0337 | 0.0689 | 2.7003 | 1.2165 | 3.9915 | 25,196,850 | 6,067,501 | 0.60× | 21.048 |
| 32768 | Dual-Backend-MLP | 2.2518 | — | — | — | — | 2.7204 | — | 14,552,069 | — | — | 40.047 |
| 32768 | PyTorch | 0.9902 | 0.9964 | 1.8821 | 0.3341 | 2.8464 | 2.2797 | 4.9064 | 33,092,036 | 11,512,215 | 1.00× | 48.103 |
| 32768 | PyTorch SGD | 1.0025 | 1.0260 | 2.0562 | 0.2447 | 2.9788 | 2.3032 | 4.0956 | 32,686,415 | 11,000,344 | 1.00× | 48.050 |
| 32768 | noMlp | 1.3384 | 1.3414 | 10.3977 | 0.0756 | 11.8761 | 2.4155 | 12.3882 | 24,483,549 | 2,759,148 | 0.24× | 62.143 |
| 32768 | tiny-nn | 1.3097 | 1.2922 | 4.2424 | 0.0839 | 5.7415 | 2.3494 | 7.4674 | 25,019,547 | 5,707,247 | 0.52× | 42.048 |

### Uniform128

| Batch | Track | Infer | Fwd | Bwd | Opt | Train | Infer E2E | Train E2E | Infer/s | Train/s | Train vs Torch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Dual-Backend-MLP | 0.1157 | — | — | — | — | 0.1353 | — | 8,642 | — | — | 0.159 |
| 1 | PyTorch | 0.1206 | 0.1434 | 0.8984 | 0.3369 | 1.3599 | 0.1620 | 1.5447 | 8,294 | 735 | 1.00× | 0.326 |
| 1 | PyTorch SGD | 0.1166 | 0.1341 | 0.6257 | 0.1413 | 0.9308 | 0.1818 | 0.9933 | 8,576 | 1,074 | 1.00× | 0.164 |
| 1 | noMlp | 0.0492 | 0.0284 | 0.0440 | 0.0176 | 0.1198 | 0.0546 | 0.1456 | 20,345 | 8,349 | 11.35× | 0.476 |
| 1 | tiny-nn | 0.0840 | 0.0605 | 0.0860 | 0.0379 | 0.2060 | 0.0734 | 0.2012 | 11,909 | 4,853 | 4.52× | 0.161 |
| 16 | Dual-Backend-MLP | 0.1075 | — | — | — | — | 0.1385 | — | 148,854 | — | — | 0.192 |
| 16 | PyTorch | 0.1218 | 0.1260 | 0.6851 | 0.2428 | 1.2340 | 0.1641 | 1.5573 | 131,372 | 12,966 | 1.00× | 0.364 |
| 16 | PyTorch SGD | 0.1137 | 0.1300 | 0.5786 | 0.1628 | 1.1039 | 0.1888 | 1.2155 | 140,766 | 14,494 | 1.00× | 0.202 |
| 16 | noMlp | 0.0338 | 0.0346 | 0.0440 | 0.0348 | 0.1260 | 0.1039 | 0.1675 | 473,485 | 127,033 | 9.80× | 0.527 |
| 16 | tiny-nn | 0.0676 | 0.0828 | 0.1519 | 0.0494 | 0.2662 | 0.1030 | 0.2218 | 236,742 | 60,096 | 4.15× | 0.194 |
| 32 | Dual-Backend-MLP | 0.1104 | — | — | — | — | 0.1258 | — | 289,939 | — | — | 0.228 |
| 32 | PyTorch | 0.2989 | 0.1434 | 0.4802 | 0.1580 | 0.9523 | 0.1559 | 1.0473 | 107,066 | 33,602 | 1.00× | 0.407 |
| 32 | PyTorch SGD | 0.2611 | 0.1413 | 0.5756 | 0.1403 | 1.2804 | 0.1700 | 1.1834 | 122,549 | 24,993 | 1.00× | 0.245 |
| 32 | noMlp | 0.0358 | 0.0369 | 0.0502 | 0.0154 | 0.1362 | 0.0532 | 0.1766 | 893,655 | 234,962 | 6.99× | 0.580 |
| 32 | tiny-nn | 0.0625 | 0.1577 | 0.1208 | 0.0440 | 0.2007 | 0.0895 | 0.2352 | 512,295 | 159,439 | 6.38× | 0.231 |
| 64 | Dual-Backend-MLP | 0.1196 | — | — | — | — | 0.1722 | — | 534,902 | — | — | 0.298 |
| 64 | PyTorch | 0.1230 | 0.1444 | 0.6226 | 0.2939 | 1.0783 | 0.2297 | 1.3114 | 520,291 | 59,354 | 1.00× | 0.493 |
| 64 | PyTorch SGD | 0.1202 | 0.1424 | 0.7763 | 0.2020 | 1.0711 | 0.1708 | 1.0667 | 532,623 | 59,753 | 1.00× | 0.331 |
| 64 | noMlp | 0.0342 | 0.0480 | 0.0655 | 0.0174 | 0.1290 | 0.0583 | 0.1707 | 1,872,659 | 496,032 | 8.36× | 0.688 |
| 64 | tiny-nn | 0.0908 | 0.0799 | 0.1037 | 0.0427 | 0.2765 | 0.0895 | 0.2571 | 704,970 | 231,481 | 3.87× | 0.303 |
| 128 | Dual-Backend-MLP | 0.1208 | — | — | — | — | 0.1468 | — | 1,059,322 | — | — | 0.439 |
| 128 | PyTorch | 0.1382 | 0.1382 | 0.6357 | 0.2130 | 1.2943 | 0.1793 | 1.4039 | 925,926 | 98,892 | 1.00× | 0.665 |
| 128 | PyTorch SGD | 0.1119 | 0.2806 | 0.5282 | 0.1198 | 0.9882 | 0.3410 | 1.4452 | 1,144,165 | 129,534 | 1.00× | 0.503 |
| 128 | noMlp | 0.0324 | 0.0338 | 0.0993 | 0.0153 | 0.1452 | 0.0748 | 0.2054 | 3,944,773 | 881,251 | 8.91× | 0.903 |
| 128 | tiny-nn | 0.0645 | 0.0612 | 0.1096 | 0.0388 | 0.2559 | 0.0920 | 0.2161 | 1,984,127 | 500,125 | 3.86× | 0.447 |
| 256 | Dual-Backend-MLP | 0.1454 | — | — | — | — | 0.1562 | — | 1,760,563 | — | — | 0.720 |
| 256 | PyTorch | 0.1238 | 0.1516 | 0.7683 | 0.2477 | 1.5174 | 0.1770 | 1.6598 | 2,067,718 | 168,709 | 1.00× | 1.009 |
| 256 | PyTorch SGD | 0.1106 | 0.2826 | 0.8430 | 0.1412 | 1.3015 | 0.1685 | 1.3269 | 2,314,815 | 196,696 | 1.00× | 0.847 |
| 256 | noMlp | 0.0696 | 0.0594 | 0.1505 | 0.0164 | 0.2263 | 0.0911 | 0.2346 | 3,676,471 | 1,131,222 | 6.71× | 1.332 |
| 256 | tiny-nn | 0.0778 | 0.0664 | 0.1300 | 0.0492 | 0.2150 | 0.1026 | 0.2390 | 3,289,474 | 1,190,476 | 6.05× | 0.736 |
| 512 | Dual-Backend-MLP | 0.1544 | — | — | — | — | 0.1747 | — | 3,316,062 | — | — | 1.282 |
| 512 | PyTorch | 0.1282 | 0.1231 | 0.7188 | 0.1608 | 1.0674 | 0.2220 | 1.4363 | 3,995,006 | 479,674 | 1.00× | 1.696 |
| 512 | PyTorch SGD | 0.1249 | 0.2958 | 0.6021 | 0.2245 | 1.4001 | 0.2681 | 1.5132 | 4,098,361 | 365,698 | 1.00× | 1.534 |
| 512 | noMlp | 0.0768 | 0.0714 | 0.2181 | 0.0195 | 0.3011 | 0.1293 | 0.3560 | 6,666,666 | 1,700,680 | 3.55× | 2.192 |
| 512 | tiny-nn | 0.0894 | 0.0860 | 0.1615 | 0.0440 | 0.3369 | 0.1451 | 0.3407 | 5,724,508 | 1,519,757 | 4.16× | 1.315 |
| 1024 | Dual-Backend-MLP | 0.1914 | — | — | — | — | 0.2256 | — | 5,350,276 | — | — | 2.407 |
| 1024 | PyTorch | 0.2499 | 0.1475 | 0.7148 | 0.1841 | 1.2104 | 0.1902 | 1.6678 | 4,098,361 | 846,024 | 1.00× | 3.071 |
| 1024 | PyTorch SGD | 0.1196 | 0.1322 | 0.6451 | 0.2460 | 1.1926 | 0.2128 | 1.6636 | 8,565,310 | 858,599 | 1.00× | 2.909 |
| 1024 | noMlp | 0.1260 | 0.1249 | 0.4209 | 0.0385 | 0.5458 | 0.1781 | 0.6477 | 8,130,081 | 1,876,173 | 2.22× | 3.910 |
| 1024 | tiny-nn | 0.0993 | 0.0922 | 0.2089 | 0.0477 | 0.3370 | 0.1454 | 0.4187 | 10,309,279 | 3,038,936 | 3.54× | 2.471 |
| 2048 | Dual-Backend-MLP | 0.3532 | — | — | — | — | 0.4027 | — | 5,799,202 | — | — | 4.657 |
| 2048 | PyTorch | 0.1301 | 0.2711 | 0.5118 | 0.2089 | 1.0250 | 0.2405 | 1.2204 | 15,736,415 | 1,998,064 | 1.00× | 5.821 |
| 2048 | PyTorch SGD | 0.1884 | 0.1577 | 0.7525 | 0.1403 | 1.0629 | 0.2723 | 1.3963 | 10,869,565 | 1,926,782 | 1.00× | 5.659 |
| 2048 | noMlp | 0.2376 | 0.2344 | 0.7956 | 0.0287 | 1.0455 | 0.3650 | 1.3168 | 8,620,689 | 1,958,864 | 0.98× | 7.348 |
| 2048 | tiny-nn | 0.1380 | 0.1413 | 0.3602 | 0.0460 | 0.5100 | 0.2530 | 0.7227 | 14,842,301 | 4,016,064 | 2.08× | 4.783 |
| 4096 | Dual-Backend-MLP | 0.5785 | — | — | — | — | 0.6911 | — | 7,080,430 | — | — | 9.157 |
| 4096 | PyTorch | 0.2499 | 0.2324 | 0.7557 | 0.1843 | 1.4612 | 0.3815 | 1.2657 | 16,393,443 | 2,803,083 | 1.00× | 11.321 |
| 4096 | PyTorch SGD | 0.2559 | 0.2335 | 0.7383 | 0.1627 | 1.5114 | 0.4467 | 1.5140 | 16,004,001 | 2,710,027 | 1.00× | 11.159 |
| 4096 | noMlp | 0.4567 | 0.4557 | 1.5636 | 0.0410 | 2.0582 | 0.6125 | 2.5623 | 8,968,610 | 1,990,050 | 0.71× | 14.223 |
| 4096 | tiny-nn | 0.3172 | 0.2888 | 0.6473 | 0.0461 | 0.9605 | 0.4466 | 1.3159 | 12,913,640 | 4,264,392 | 1.57× | 9.408 |
| 8192 | Dual-Backend-MLP | 1.6834 | — | — | — | — | 1.8074 | — | 4,866,365 | — | — | 18.157 |
| 8192 | PyTorch | 0.4557 | 0.4607 | 1.0670 | 0.2468 | 1.8439 | 0.7226 | 2.2720 | 17,977,528 | 4,442,748 | 1.00× | 22.321 |
| 8192 | PyTorch SGD | 0.4792 | 0.4700 | 1.1346 | 0.2579 | 1.5247 | 0.8485 | 2.2849 | 17,094,017 | 5,372,733 | 1.00× | 22.159 |
| 8192 | noMlp | 0.9001 | 0.8785 | 3.0606 | 0.0358 | 4.3099 | 1.1540 | 4.3866 | 9,101,251 | 1,900,731 | 0.43× | 27.973 |
| 8192 | tiny-nn | 0.6011 | 0.6039 | 1.3034 | 0.0532 | 1.9108 | 0.8970 | 2.6099 | 13,628,620 | 4,287,245 | 0.80× | 18.658 |
| 16384 | Dual-Backend-MLP | 3.0915 | — | — | — | — | 3.3176 | — | 5,299,768 | — | — | 36.157 |
| 16384 | PyTorch | 0.8755 | 0.8561 | 1.8225 | 0.1924 | 2.6031 | 1.3863 | 3.9096 | 18,713,450 | 6,294,024 | 1.00× | 44.321 |
| 16384 | PyTorch SGD | 0.8468 | 0.8592 | 1.9210 | 0.2519 | 2.8826 | 1.6439 | 4.0656 | 19,347,037 | 5,683,837 | 1.00× | 44.159 |
| 16384 | noMlp | 1.7540 | 1.7336 | 6.4932 | 0.0748 | 8.4490 | 2.4054 | 9.4744 | 9,341,020 | 1,939,159 | 0.31× | 55.473 |
| 16384 | tiny-nn | 1.1794 | 1.1991 | 2.6849 | 0.0642 | 3.8943 | 1.6171 | 4.5917 | 13,891,904 | 4,207,205 | 0.74× | 37.158 |
| 32768 | Dual-Backend-MLP | 4.6336 | — | — | — | — | 5.0785 | — | 7,071,823 | — | — | 72.157 |
| 32768 | PyTorch | 1.7787 | 1.8053 | 3.9752 | 0.4372 | 5.7672 | 3.1120 | 7.5375 | 18,422,568 | 5,681,818 | 1.00× | 88.321 |
| 32768 | PyTorch SGD | 1.7746 | 1.6988 | 4.0189 | 0.3789 | 5.7498 | 3.1280 | 7.8053 | 18,465,089 | 5,699,020 | 1.00× | 88.159 |
| 32768 | noMlp | 3.4386 | 3.4324 | 13.3632 | 0.1248 | 15.5412 | 4.9748 | 18.4188 | 9,529,482 | 2,108,454 | 0.37× | 110.473 |
| 32768 | tiny-nn | 2.4392 | 2.4259 | 5.8726 | 0.1783 | 8.4920 | 3.8148 | 10.2582 | 13,434,089 | 3,858,676 | 0.68× | 74.158 |
