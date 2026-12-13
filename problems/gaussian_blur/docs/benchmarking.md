# Benchmarking

[← Gaussian Blur](../README.md) · [Design](design.md) · [Results](results.md) · **Benchmarking** · [Profiling](profiling.md)

Gaussian Blur uses the shared runner in [lab/bench.py](../../../lab/bench.py) through a thin
driver, [run.py](../benchmarks/run.py), which swaps `cases.BENCH_CASES` for one of the
study's sweeps. The scripts are conv1d's, adapted: lab-wide rules are in the
[benchmark policy](../../../docs/benchmarking.md).

## Reproduce

On cuda.0, from a checkout of this repository:

```bash
PYTHON=.venv/bin/python bash problems/gaussian_blur/benchmarks/sweep.sh artifacts/gaussian_blur 960
PYTHONPATH=. .venv/bin/python -m problems.gaussian_blur.benchmarks.precision \
    artifacts/gaussian_blur/precision.json
# where matplotlib is installed, after copying measured_summary.json:
python -m problems.gaussian_blur.benchmarks.plot artifacts/gaussian_blur
```

[sweep.sh](../benchmarks/sweep.sh) runs, in order:

1. **Correctness gate.** The full test suite (`tests.log`), then Compute Sanitizer memcheck,
   racecheck, synccheck and initcheck over the CUDA and Triton tests. A failure stops the
   sweep.
2. **Three complete runs**, each of:
   - conv1d's [fma_peak.py](../../convolution_1d/benchmarks/fma_peak.py), unchanged: the
     FP32 FFMA ceiling and the SM clock it sustains (`fma_peak_{1,2,3}.json`).
   - **K sweep** (`ksweep_*.json`): 4096², K × K Gaussians, K = 3, 5, 7, 9, 15, 31, 63,
     every kernel and cuDNN, FP32 and FP16.
   - **Size sweep** (`nsweep_*.json`): K = 15, 1024² to 8192², the same backends; sides are
     dense around the expected L2 boundaries (comment in run.py).
   - **Factorization** (`factor_*`, `factor_memo_*`): the separable backends at 512² (K = 7)
     and 4096² (K = 15), with the real per-call factorization and with memoized factors.
   - **Copy control** (`copy_*.json`): 07's `cuda_vec` and `a.clone()` on every image size:
     2·h·w·e bytes, the logical traffic of a blur. A plain copy, the bandwidth ceiling.
3. **Nsight Compute**: 66 single-call reports with the metric set in
   [profiling](profiling.md), and 12 more for the intermediate across the L2.
4. **Nsight Systems**: 20 back-to-back calls of each separable backend and the tile kernel,
   at 512² and 4096², for launches per call and the gaps between them.
5. **Static SASS** and resource usage of the CUDA extension (`sass/`).
6. [summarize.py](../benchmarks/summarize.py), which writes the tracked
   [measured_summary.json](../benchmarks/measured_summary.json) and prints the tables in
   [results](results.md). `SKIP_BENCH=1` reuses existing benchmark JSON and only re-profiles.

[precision.py](../benchmarks/precision.py) measures the error of the low-precision
intermediate (`precision_summary.json`).

## What one sample measures

- Each backend is checked against the PyTorch reference on the same inputs before it is
  timed; a mismatch stops the run.
- A sample is one call through the public API, timed with CUDA events on the current stream
  (`--scope device`), after 25 warm-up calls; 100 samples per case and backend. Each table
  value is the median of the three run medians.
- **Separable factors are memoized** per kernel tensor (`memoize_factors` in run.py). Every
  separable call otherwise copies the kernel to the host, runs an FP64 SVD and copies the
  factors back, which synchronizes the stream: CUDA events would then time the host. With
  memoization a timed call launches only its kernels (plus the factor uploads to
  `__constant__`). The `factor` sweep measures the real path.
- Inputs are reused and the output is allocated inside the call. The previous output is
  still referenced while the next is allocated, so about 3·h·w·e bytes stay live between
  samples, plus the two-pass intermediate during a call.
- Kernels are Gaussians, so the separable backends take their separable path; the direct
  kernels' time does not depend on the kernel's values.
