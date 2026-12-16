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

## Cluster comparison

The separate cluster experiment uses the same cached factors and K sweep as the
original study. Run from the repository root in the CUDA environment.

```bash
python -m pytest -q problems/gaussian_blur
for tool in memcheck racecheck synccheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 1 python -m pytest -q \
    problems/gaussian_blur -k cluster_seams || exit 1
done
for r in 1 2 3; do
  python -m problems.gaussian_blur.benchmarks.run ksweep \
    --backends cuda_sep_cluster cuda_sep_fused cuda_sep_2pass --dtypes fp32 fp16 \
    --output "artifacts/gaussian_blur/cluster/cluster_$r.json" || exit 1
done
metrics=smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,launch__registers_per_thread
metrics+=,launch__shared_mem_per_block_dynamic,sm__warps_active.avg.pct_of_peak_sustained_active
metrics+=,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,launch__cluster_size
for b in cuda_sep_cluster cuda_sep_fused; do
  ncu --profile-from-start off --cache-control none --metrics "$metrics" \
    -o "artifacts/gaussian_blur/cluster/$b" \
    python -m problems.gaussian_blur.benchmarks.capture "$b" fp32 4096 63
done
```

Confirm that Nsight reports `gaussian_blur_cluster` and cluster dimensions 1 × 2 × 1.
On devices without cluster support the public backend uses the fallback described
in the [design](design.md#3-sharing-the-vertical-halo-inside-a-cluster).

## Persistent strip comparison

Repeat the [cluster comparison](#cluster-comparison) with the commands below
to include the persistent variant. Keep the same environment and profiler
metric list. The grid for the persistent 4096² case should be 128 × 2 blocks
with a 1 × 2 × 1 cluster. Check the kernel name to rule out fallback.

```bash
set -e
python -m pytest -q problems/gaussian_blur
for tool in memcheck racecheck synccheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 1 python -m pytest -q \
    problems/gaussian_blur -k persistent_ring
done
out=artifacts/gaussian_blur/persistent
backends=(cuda_sep_persistent cuda_sep_cluster cuda_sep_fused cuda_sep_2pass)
for r in 1 2 3; do
  python -m problems.gaussian_blur.benchmarks.run ksweep \
    --backends "${backends[@]}" --dtypes fp32 fp16 --output "$out/strip_$r.json"
done
metrics=smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,launch__registers_per_thread
metrics+=,launch__shared_mem_per_block_dynamic,sm__warps_active.avg.pct_of_peak_sustained_active
metrics+=,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,launch__cluster_size
for b in "${backends[@]}"; do
  ncu --profile-from-start off --cache-control none --metrics "$metrics" \
    -o "$out/$b" python -m problems.gaussian_blur.benchmarks.capture "$b" fp32 4096 63
done
```

Sum `smsp__sass_thread_inst_executed_op_ffma_pred_on.sum` over all kernels in
a call and divide by 4096². For the two-pass backend both launches count.
