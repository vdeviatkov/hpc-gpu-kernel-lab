"""What storing the separable intermediate in the input dtype costs (cuda_sep_2pass_lowp).

python -m problems.gaussian_blur.benchmarks.precision artifacts/gaussian_blur/precision.json

4096 x 4096 unit-normal images, K x K Gaussians, FP16 and BF16. The exact result is F.conv2d
in FP64 on the same (exactly converted) inputs, whose error is negligible next to FP16/BF16
rounding. For each backend: the largest error and the RMS error in units of the output's
unit roundoff relative to max |exact|, and the fraction of outputs that differ from
cuda_sep_2pass (the same algorithm with an FP32 intermediate).
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from lab.data import Sampler
from problems.gaussian_blur import api, cases
from problems.gaussian_blur.benchmarks.run import memoize_factors

BACKENDS = (
    "cuda_direct_tile",
    "cuda_sep_2pass",
    "cuda_sep_2pass_lowp",
    "cuda_sep_fused",
    "pytorch",
)


def main():
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/gaussian_blur/precision.json")
    memoize_factors()
    results = []
    for dtype_name in ("fp16", "bf16"):
        dtype = api.DTYPES[dtype_name]
        u = torch.finfo(dtype).eps / 2
        for k in (3, 7, 15, 31, 63):
            image, kernel = cases.make_inputs(
                cases._case(4096, 4096, k, k), Sampler(dtype, "cuda", seed=31)
            )
            exact = F.conv2d(
                image.double()[None, None], kernel.double()[None, None], padding=k // 2
            )[0, 0]
            scale = exact.abs().max().item() * u
            outs = {b: api.gaussian_blur(image, kernel, backend=b) for b in BACKENDS}
            for backend, out in outs.items():
                err = (out.double() - exact).abs()
                row = dict(
                    dtype=dtype_name, k=k, backend=backend,
                    max_error_units=err.max().item() / scale,
                    rms_error_units=err.pow(2).mean().sqrt().item() / scale,
                    differs_from_2pass=(out != outs["cuda_sep_2pass"]).double().mean().item(),
                )  # fmt: skip
                results.append(row)
                print(
                    f"{dtype_name} K={k:2d} {backend:20s} "
                    f"max {row['max_error_units']:6.2f} u·max|y| rms {row['rms_error_units']:6.3f} "
                    f"differs from 2pass {row['differs_from_2pass']:.1%}"
                )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
