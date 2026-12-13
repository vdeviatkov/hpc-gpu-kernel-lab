#!/usr/bin/env bash
# Reproduce the recorded Gaussian Blur results. Run from the repository root on an NVIDIA host.
# Usage: sweep.sh [output_dir] [peak_gb_s]
set -euo pipefail
out=${1:-artifacts/gaussian_blur}
peak=${2:-960}
python=${PYTHON:-python}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$PWD/artifacts/torch_extensions}
export PYTHONPATH=${PYTHONPATH:-$PWD}
mkdir -p "$out/ncu" "$out/nsys" "$out/sass"
# `cuda` and `triton` are aliases of cuda_sep_fused and triton_sep and are not timed
# separately. cuDNN (pytorch) is timed everywhere: one-channel conv2d is slow, but at most
# about 200 ms per call (FP16, K = 63).
kernels=(cuda_direct cuda_direct_const cuda_direct_tile cuda_sep_2pass cuda_sep_2pass_lowp)
kernels+=(cuda_sep_fused triton_direct triton_sep)
separable=(cuda_sep_2pass cuda_sep_2pass_lowp cuda_sep_fused triton_sep)
side_profile=4096
metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second
metrics+=,dram__bytes_op_read.sum,dram__bytes_op_write.sum
metrics+=,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed
metrics+=,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct
metrics+=,lts__t_sector_op_read_hit_rate.pct,lts__t_sector_op_write_hit_rate.pct
metrics+=,l1tex__throughput.avg.pct_of_peak_sustained_active
metrics+=,l1tex__lsuin_requests.sum,l1tex__lsuin_requests.avg.pct_of_peak_sustained_active
metrics+=,l1tex__data_pipe_lsu_wavefronts.sum
metrics+=,l1tex__data_pipe_lsu_wavefronts.avg.pct_of_peak_sustained_active
metrics+=,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum
metrics+=,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
metrics+=,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
metrics+=,smsp__inst_executed_pipe_fma.sum,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active
metrics+=,smsp__inst_executed.sum,smsp__issue_active.avg.pct_of_peak_sustained_active
metrics+=,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio
metrics+=,smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio
metrics+=,smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio
metrics+=,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
metrics+=,smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio
metrics+=,smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio
metrics+=,launch__registers_per_thread,launch__occupancy_limit_registers
metrics+=,launch__occupancy_limit_shared_mem,launch__shared_mem_per_block_dynamic
metrics+=,sm__maximum_warps_per_active_cycle_pct,sm__warps_active.avg.pct_of_peak_sustained_active
metrics+=,launch__grid_size,launch__block_size

if [[ ${SKIP_BENCH:-0} != 1 ]]; then
  # Correctness gate: never time or profile a backend that fails its tests.
  "$python" -m pytest -q -p no:cacheprovider problems/gaussian_blur > "$out/tests.log" 2>&1
  for tool in memcheck racecheck synccheck initcheck; do
    compute-sanitizer --tool "$tool" --target-processes all --error-exitcode 1 \
      "$python" -m pytest -q -p no:cacheprovider problems/gaussian_blur -k "cuda or triton" \
      > "$out/sanitizer_$tool.log" 2>&1
  done
  run=(-m problems.gaussian_blur.benchmarks.run)
  for r in 1 2 3; do
    # The FFMA ceiling is a property of the GPU: conv1d's measurement, unchanged.
    "$python" -m problems.convolution_1d.benchmarks.fma_peak "$out/fma_peak_$r.json" \
      > "$out/fma_peak_$r.log" 2>&1
    "$python" "${run[@]}" ksweep --backends pytorch "${kernels[@]}" --dtypes fp32 fp16 \
      --copy-reference --peak-gb-s "$peak" --output "$out/ksweep_$r.json" > "$out/ksweep_$r.log" 2>&1
    "$python" "${run[@]}" nsweep --backends pytorch "${kernels[@]}" --dtypes fp32 fp16 \
      --copy-reference --peak-gb-s "$peak" --output "$out/nsweep_$r.json" > "$out/nsweep_$r.log" 2>&1
    for sweep in factor factor_memo; do
      "$python" "${run[@]}" "$sweep" --backends "${separable[@]}" --dtypes fp32 \
        --peak-gb-s "$peak" --output "$out/${sweep}_$r.json" > "$out/${sweep}_$r.log" 2>&1
    done
    # 07's cuda_vec on side x side matrices: the bandwidth ceiling, not a blur.
    "$python" "${run[@]}" copy --backends pytorch cuda_vec --dtypes fp32 fp16 --peak-gb-s "$peak" \
      --output "$out/copy_$r.json" > "$out/copy_$r.log" 2>&1
  done
fi

# One call per report. Caches are not flushed (--cache-control none), so the column pass
# can find the row pass's intermediate in L2, as it does in the timed loop.
profile() { # name backend dtype side k [capture args...]
  local name=$1 backend=$2 dtype=$3 side=$4 k=$5
  shift 5
  ncu --profile-from-start off --cache-control none --metrics "$metrics" -f -o "$out/ncu/$name" \
    "$python" -m problems.gaussian_blur.benchmarks.capture "$backend" "$dtype" "$side" "$k" "$@" \
    > "$out/ncu/$name.log" 2>&1
  local report="$out/ncu/$name.ncu-rep"
  [[ -f "${report}z" ]] && report="${report}z"
  ncu --import "$report" --page raw --csv > "$out/ncu/$name.csv"
}
for dtype in fp32 fp16; do
  for k in 3 7 15 63; do
    for backend in "${kernels[@]}"; do
      profile "${backend}_${dtype}_k${k}" "$backend" "$dtype" "$side_profile" "$k"
    done
  done
  profile "copy_cuda_vec_${dtype}" copy_cuda_vec "$dtype" "$side_profile" 1
done
# The intermediate across the L2 boundary: two-pass against fused, K = 15, FP32.
for side in 1024 1792 2048 2896 4096 8192; do
  for backend in cuda_sep_2pass cuda_sep_fused; do
    profile "l2_${backend}_fp32_s${side}" "$backend" fp32 "$side" 15
  done
done

# Launch count and gaps: 20 back-to-back calls per capture, at the source's size and at
# 4096 x 4096.
for side in 512 4096; do
  for backend in "${separable[@]}" cuda_direct_tile; do
    name="${backend}_fp32_s${side}_k15"
    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
      --force-overwrite true -o "$out/nsys/$name" \
      "$python" -m problems.gaussian_blur.benchmarks.capture "$backend" fp32 "$side" 15 --calls 20 \
      > "$out/nsys/$name.log" 2>&1
    nsys stats --report cuda_gpu_trace --format csv --force-export true \
      --output "$out/nsys/$name" "$out/nsys/$name.nsys-rep" >> "$out/nsys/$name.log" 2>&1
  done
done

# Static SASS and resource usage of the built extension.
so="$TORCH_EXTENSIONS_DIR/gpu_lab_gaussian_blur/gpu_lab_gaussian_blur.so"
cuobjdump --dump-sass "$so" > "$out/sass/cuda.sass"
cuobjdump --dump-resource-usage "$so" > "$out/sass/resources.txt"

"$python" -m problems.gaussian_blur.benchmarks.summarize "$out"
