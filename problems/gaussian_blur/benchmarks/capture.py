"""Checked launches inside a CUDA profiler capture range, for Nsight Compute and Systems.

ncu --profile-from-start off --metrics ... \\
    python -m problems.gaussian_blur.benchmarks.capture cuda_sep_2pass fp32 4096 15

Like conv1d's capture.py, but takes the image side and a K x K Gaussian kernel (or the
source's random kernel with --random), passes cuda_direct_tile's reg_outputs, can repeat
the call (--calls, for launch gaps in nsys) and can capture 07 · Matrix Copy's cuda_vec on
a side x side matrix (`copy_cuda_vec`), the bandwidth control. Factors are memoized as in
run.py, so a captured call launches only the kernels. Inputs, compilation, the reference
check and warm-up all happen before cudaProfilerStart.
"""

import argparse

import torch

from lab.data import Sampler
from problems.gaussian_blur import api, cases
from problems.gaussian_blur.benchmarks.run import memoize_factors


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("backend", help="a gaussian_blur backend, or copy_cuda_vec")
    p.add_argument("dtype", choices=list(api.DTYPES))
    p.add_argument("side", type=int, help="image height and default width")
    p.add_argument("--width", type=int, help="override width for rectangular images")
    p.add_argument("k", type=int, help="kernel height and width (odd)")
    p.add_argument("--random", action="store_true", help="the source's random kernel")
    p.add_argument("--reg-outputs", type=int, default=None)
    p.add_argument("--calls", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    args = p.parse_args()
    width = args.side if args.width is None else args.width
    dtype = api.DTYPES[args.dtype]
    s = Sampler(dtype, "cuda", seed=2026)

    if args.backend == "copy_cuda_vec":
        from problems.matrix_copy import api as copy_api

        a = s.randn(args.side, width)

        def call():
            return copy_api.matrix_copy(a, backend="cuda_vec")

    else:
        memoize_factors()
        kind = "random" if args.random else "gaussian"
        image, kernel = cases.make_inputs(cases._case(args.side, width, args.k, args.k, kind), s)
        options = {} if args.reg_outputs is None else {"reg_outputs": args.reg_outputs}

        def call():
            return api.gaussian_blur(image, kernel, backend=args.backend, **options)

        rtol, atol = api.TOLERANCES[dtype]
        torch.testing.assert_close(call(), api.gaussian_blur(image, kernel), rtol=rtol, atol=atol)

    for _ in range(args.warmup):
        call()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(args.calls):
        call()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    print(f"captured {args.backend} {args.dtype} {args.side}x{width} k={args.k} calls={args.calls}")


if __name__ == "__main__":
    main()
