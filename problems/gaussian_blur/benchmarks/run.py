"""Run lab.bench over one of this study's sweeps instead of cases.BENCH_CASES.

python -m problems.gaussian_blur.benchmarks.run ksweep --backends cuda_direct triton_sep \\
    --dtypes fp32 fp16 --output artifacts/gaussian_blur/ksweep_1.json

Sweeps (the first argument; the rest are lab.bench options):

- ksweep  4096 x 4096, K x K Gaussians, K in KSWEEP: where separable starts to beat direct,
          against the roofline. Direct intensity runs from 2.25 to 1985 FLOP/B (FP32).
- nsweep  K = 15, square images from 1024 to 8192 (NSWEEP): where the two-pass kernels,
          whose FP32 intermediate adds 8 bytes per pixel of traffic, part ways with the
          fused kernel at the 64 MiB L2.
- strips  K = 63, height 4096, changing only width to vary the number of persistent
          clusters while keeping the number of steps per cluster fixed at each size.
- factor  the separable backends with the real per-call factorization (a host SVD that
          copies the kernel back and synchronizes): its cost, at the source's 512 x 512
          size and at 4096 x 4096.
- factor_memo  the same cases with memoized factors, the kernels alone.
- copy    07 · Matrix Copy's cuda_vec on every image size above: 2·h·w·e bytes, the
          logical traffic of a blur, and the bandwidth ceiling. Not a blur and never
          compared with the reference.

Every sweep except `factor` times the kernels with api.separable_factors memoized per
kernel tensor (memoize_factors): lab.bench reuses its inputs between samples, so each
kernel is factored once and its FP32 factors stay on the device. Every timed backend is
first checked against the PyTorch reference by lab.bench.
"""

import sys
from pathlib import Path

from lab import bench
from problems.gaussian_blur import api, cases

SIDE_KSWEEP = 4096
KSWEEP = [3, 5, 7, 9, 15, 31, 63]
K_NSWEEP = 15
# 3 h w e bytes stay live between lab.bench samples (image plus the previous and the new
# output); the two-pass kernels add their intermediate, 8 h w bytes in FP32 (4 h w in
# lowp FP16). Against the 64 MiB L2 that puts the expected boundaries at about:
#   FP32: two-pass 1830^2, fused 2360^2;  FP16: two-pass 2190^2, lowp 2590^2, fused 3340^2.
NSWEEP = [1024, 1448, 1792, 2048, 2304, 2560, 2896, 3584, 4096, 5792, 8192]

SWEEPS = {
    "ksweep": [cases._case(SIDE_KSWEEP, SIDE_KSWEEP, k, k) for k in KSWEEP],
    "nsweep": [cases._case(n, n, K_NSWEEP, K_NSWEEP) for n in NSWEEP],
    "strips": [cases._case(4096, w, 63, 63) for w in (512, 1024, 2048, 4096, 8192)],
    "factor": [cases._case(512, 512, 7, 7), cases._case(4096, 4096, 15, 15)],
}
SWEEPS["factor_memo"] = SWEEPS["factor"]


def copy_cases():
    sizes = sorted(set(NSWEEP) | {SIDE_KSWEEP, 512})
    return [{"m": n, "n": n} for n in sizes]


def memoize_factors():
    """Factor each kernel tensor once and keep its factors on the kernel's device.

    Keyed by object identity, holding a reference to the kernel so its id cannot be reused;
    the benchmark never modifies a kernel in place. The implementations move factors with
    .to(image.device), a no-op for these, so a timed call neither copies nor synchronizes.
    """
    factor = api.separable_factors
    memo = {}

    def memoized(kernel):
        key = id(kernel)
        if key not in memo:
            factors = factor(kernel)
            if factors is not None:
                factors = tuple(f.to(kernel.device) for f in factors)
            memo[key] = (kernel, factors)
        return memo[key][1]

    api.separable_factors = memoized


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in (*SWEEPS, "copy"):
        raise SystemExit(f"usage: run.py {{{','.join((*SWEEPS, 'copy'))}}} [lab.bench options]")
    sweep, rest = sys.argv[1], sys.argv[2:]
    if sweep == "copy":
        from problems.matrix_copy import cases as matrix_copy_cases

        args = bench.parser().parse_args(["matrix_copy", *rest])
        matrix_copy_cases.BENCH_CASES = copy_cases()
    else:
        args = bench.parser().parse_args(["gaussian_blur", *rest])
        if sweep != "factor":
            memoize_factors()
        cases.BENCH_CASES = SWEEPS[sweep]
    args.output = args.output or Path(f"artifacts/gaussian_blur/{sweep}.json")
    bench.run_problem(args)


if __name__ == "__main__":
    main()
