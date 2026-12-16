# Profiling

[← Gaussian Blur](../README.md) · [Design](design.md) · [Results](results.md) · [Benchmarking](benchmarking.md) · **Profiling**

The [roofline](results.md#roofline-including-the-cluster-kernels) uses modeled
work and CUDA-event times. For executed FP32 FMAs at K = 63, see the
[profiler comparison](results.md#profiler-check-at-k--63).

Every Nsight Compute report is one call captured by [capture.py](../benchmarks/capture.py),
after the backend has been checked against the reference, compiled and warmed up, with
separable factors memoized as in the timed sweeps. Caches are **not** flushed
(`--cache-control none`): the column pass of a two-pass kernel must be able to find the
row pass's intermediate in L2, as it does in the timed loop. Lab-wide guidance is in the
[profiling plan](../../../docs/profiling.md).

```bash
ncu --profile-from-start off --cache-control none --metrics "$metrics" \
  -o artifacts/gaussian_blur/ncu/cuda_sep_2pass_fp32_k15 \
  .venv/bin/python -m problems.gaussian_blur.benchmarks.capture cuda_sep_2pass fp32 4096 15
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  -o artifacts/gaussian_blur/nsys/cuda_sep_2pass_fp32_s512_k15 \
  .venv/bin/python -m problems.gaussian_blur.benchmarks.capture cuda_sep_2pass fp32 512 15 --calls 20
```

`$metrics` is the list in [sweep.sh](../benchmarks/sweep.sh). capture.py takes the image
side and K (a K × K Gaussian, or the source's random kernel with `--random`),
`--reg-outputs R` for the tile kernel, and `copy_cuda_vec` for 07's copy kernel.

## Reports

| Reports | Count | Contents |
|---|---:|---|
| `ncu/<backend>_<dtype>_k<K>` | 64 | Baseline CUDA and Triton kernels, FP32 and FP16, K = 3, 7, 15, 63, 4096² |
| `cluster_sizes/<backend>` | 6 | FP32 at 4096² and K = 63, including independent pairs and 2-, 4- and 8-block persistent strips |
| `cluster_sizes/narrow_<backend>` | 3 | FP32 at height 4096, width 512 and K = 63, one per persistent size |
| `ncu/copy_cuda_vec_<dtype>` | 2 | 07's copy at 4096²: the bandwidth control |
| `ncu/l2_<backend>_fp32_s<side>` | 12 | `cuda_sep_2pass` and `cuda_sep_fused`, K = 15, 1024² to 8192²: the intermediate across the L2 |
| `nsys/<backend>_fp32_s<side>_k15` | 10 | 20 calls of each separable backend and the tile kernel at 512² and 4096² |
| `sass/cuda.sass`, `sass/resources.txt` | 2 | `cuobjdump` of the built extension |

A two-pass capture holds two kernels (three in FP16 for the const-memory kernels, whose
kernel conversion is a small kernel); [summarize.py](../benchmarks/summarize.py) sums time,
traffic, requests and instructions over them, time-weights the FMA-pipe and L2 hit rates,
and reports occupancy and registers from the longest kernel.

## Metrics and the question each answers

| Metric | Question |
|---|---|
| `l1tex__lsuin_requests.sum` per warp-FMA | Load requests per FMA, conv1d's metric: direct 2, const 1, windows 1/R plus overhead |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` per warp-FMA, `..._bank_conflicts_..._ld/st` | Shared-memory reads per FMA in the tile, fused and row-pass kernels, and their bank conflicts |
| `dram__bytes_op_read/write.sum` per pixel | DRAM traffic against the model: 2·e direct and fused, 2·e + 8 two-pass (2·e + 2·e lowp) |
| `lts__t_sector_op_read_hit_rate.pct`, `..._write_hit_rate.pct` (per kernel) | Whether the column pass finds the intermediate in L2 |
| `sm__pipe_fma_cycles_active`, `smsp__inst_executed_pipe_fma`, `smsp__inst_executed` | How close each kernel gets to compute-bound, and its instructions per FMA |
| `launch__occupancy_limit_shared_mem`, `launch__shared_mem_per_block_dynamic`, `sm__maximum_warps_per_active_cycle_pct`, `sm__warps_active` | Shared memory against occupancy: the tile kernel's chunks, the fused kernel's tile |
| `smsp__average_warps_issue_stalled_*` | Which pipe or barrier the warps wait on |
| nsys `cuda_gpu_trace` | Kernels and memcpys per call, GPU span per call, gaps between operations |
| SASS `LDCU`/`LDC` on `c[0x3]` | Whether `__constant__` weights load once per warp (uniform) or per lane |
