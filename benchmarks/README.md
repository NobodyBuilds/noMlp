# Reproduce the GPU benchmarks

Run from the noMlp repository root with 64-bit Python, Git, CMake 3.24+, CUDA with nvcc and cuBLAS, and a compatible C++20 host compiler. Use a CUDA-enabled PyTorch installation with NumPy and Pillow. [requirements.txt](requirements.txt) lists the Python packages. The tested versions are in [the report](BENCHMARK_REPORT.md). Run on GPU 0 with other GPU applications closed where possible.

```powershell
python benchmarks/run.py --with-modes
```

This command builds Release targets, validates and times all cases, then publishes the report, CSV files, JSON and figures. An uninterrupted new run replaces the local results. Copy any earlier run you want to retain first. The full run may take several minutes. Large model initialization can sit on CPU for minutes with low GPU activity.

## Build and dependencies

- The build probes nvcc installations on PATH, CUDA_PATH and standard installation paths. It reuses the repository's CMake compiler checks, including the x64 MSVC fallback on Windows. The CUDA architecture comes from PyTorch. All build products are under `benchmarks/build`. Windows was tested. Linux requires a CUDA-supported C++20 compiler and Make or Ninja.
- Sources under `benchmarks/deps` stay out of Git and the main library. [deps.json](deps.json) pins commits and normalized SHA-256 digests for the files compiled. Missing tiny-nn and Dual sources are cloned automatically. You can also populate `deps/tiny` and `deps/dual` from the pinned repositories, keeping their directory structure. Only the GPU subset is needed. The run on this machine used verified source files retrieved through GitHub when Git DNS was unavailable.
- The optional tiny-cuda-nn binding is discovered in Python or built under `deps/python` using the pinned upstream repository with recursive submodules, the detected architecture and one build job. A source build may also need the Python packages ninja and setuptools. To request it separately, run `python benchmarks/install_tcnn.py` after the CMake build. If unavailable, the suite records the reason and continues. The binding remains unverified here. The direct FP16 kernel track uses the bundled NVIDIA source excerpts with their license and runs independently of the binding.
- The suite requires PyTorch for the FP64 reference, CUDA events and the baseline. Python dependency detection does not change your global environment. For a fresh environment, install a CUDA-enabled PyTorch wheel appropriate to your driver before `python -m pip install -r benchmarks/requirements.txt`.

## Execution modes

The `--with-modes` option adds 74 cases. For an existing primary run on the same revision and hardware, run `python benchmarks/modes.py`, then `python benchmarks/report.py` and `python benchmarks/verify.py`. This does not retime the primary cases. Set `--skip-tcnn-build` on run.py to skip the optional Python binding build. The bundled direct NVIDIA kernel still runs with `--with-modes`.

[build_modes.py](build_modes.py) uses the host compiler from the primary build and the libraries bundled with your installed CUDA-enabled PyTorch wheel. It builds the native ATen bridge and the pinned FullyFusedMLP inference kernels. The compiled track uses the cudagraphs backend. [modes.json](results/modes.json) is a separate raw data file. The report checks the core revision, GPU and software match before joining it to the original sweep. Keep both JSON files together. Avoid resuming after changing adapters.

## Commands

| Command from repository root | Purpose |
|---|---|
| `python benchmarks/run.py --smoke` | Build and exercise two short cases without replacing the published sweep |
| `python benchmarks/run.py --no-build` | Use already built adapters and installed bindings |
| `python benchmarks/run.py --resume` | Continue interrupted output on the same setup, keeping recorded failures |
| `python benchmarks/report.py` | Regenerate all tables and graphs from raw.json and optional modes.json using Python and Pillow, without CUDA |
| `python benchmarks/verify.py` | Check coverage, comparisons, CSV counts and image integrity offline |

Use a fresh run after modifying any harness or dependency. An interrupted run keeps each completed case in raw.json. Resume checks core revision, library pins and device metadata. It does not detect every possible harness edit. The project README is a snapshot of the published run and is left untouched by local reruns.

## Reading results

[Methodology](method.md) explains workloads, validation gates, timing and memory accounting. Each raw record identifies an architecture, batch, backend and optimizer. `none` denotes Dual inference only. The PyTorch SGD control is separate. Inference ratios use the primary PyTorch run. Only matched FP32 operations receive speedups, calculated as baseline time divided by candidate time. A missing ratio means the baseline or candidate was unavailable, failed or used another optimizer or precision.

[results/raw.json](results/raw.json) is the source of truth. It contains environment metadata, the launch probe, individual timings, validation errors, utilization samples and loss traces. [cases.csv](results/cases.csv) includes failures, omissions and per-case memory. [summary.csv](results/summary.csv) and [summary.json](results/summary.json) contain all distributions. The `_burst` measurements are per-call averages over eight repeated operations and `_e2e` measurements include transfers. [graphs](results/graphs/) contains matching PNG and SVG figures. The renderer uses Pillow and native SVG primitives.
