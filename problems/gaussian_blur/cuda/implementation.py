"""CUDA Gaussian blur variants, built lazily and launched on the current PyTorch stream.

variant 0 (cuda_direct): one output pixel per thread, the full KH x KW loop, image and
kernel read from global memory. variant 1 (cuda_direct_const): the same loop with the
kernel converted to FP32 in __constant__ memory, at most MAX_CONST_TAPS taps. variant 2
(cuda_direct_tile): a shared tile plus 2-D halo, REG_OUTPUTS outputs per thread from a
sliding register window along x, weights in __constant__ as in variant 1, kernel walked in
TILE_CHUNK x TILE_CHUNK chunks.

Separable variants take FP32 factors from api.separable_factors: 3 (cuda_sep_2pass) a row
pass into an FP32 intermediate in global memory, then a column pass; 4
(cuda_sep_2pass_lowp) the same with the intermediate in the input dtype; 5
(cuda_sep_fused, the default) both passes in one kernel through shared memory. Variant 6
(cuda_sep_cluster) exchanges halo rows within a two-block cluster for KH <= 65 on
cluster-capable devices, otherwise using the existing fused path. Variant 7
(cuda_sep_persistent) streams the full height through a per-block ring for KH <= 129,
with 2, 4 or 8 blocks (named _4 and _8 for benchmarking). If the requested size
is unavailable, the persistent path falls back to FP32 two-pass. A kernel
separable_factors rejects, or one with KH + KW > MAX_CONST_TAPS, runs cuda_direct_tile
instead (cuda_direct past MAX_CONST_TAPS taps), so every variant accepts every kernel.
The factorization is an FP64 SVD on the host: it copies the kernel back and synchronizes
the stream on every call. See cuda/kernels.cu.
"""

from pathlib import Path

import torch

from lab.cuda_ext import load_extension
from problems.gaussian_blur import api

IMPLEMENTED = True
VARIANT_NAMES = (
    "direct",
    "direct_const",
    "direct_tile",
    "sep_2pass",
    "sep_2pass_lowp",
    "sep_fused",
    "sep_cluster",
    "sep_persistent",
)
SEPARABLE_VARIANTS = (3, 4, 5, 6, 7)
DEFAULT_VARIANT = 5  # the `cuda` backend
MAX_CONST_TAPS = 16384  # 64 KiB of FP32; must match kMaxConstTaps in kernels.cu
TILE_CHUNK = 32  # must match kTileChunk in kernels.cu
REG_OUTPUTS = 8  # default R; must match kTileRegOutputs in kernels.cu
REG_OUTPUT_CHOICES = (2, 4, 8)  # compiled R for variant 2


def extension():
    return load_extension("gpu_lab_gaussian_blur", Path(__file__).parent)


def direct_fallback(kernel):
    """The variant a separable variant runs for a kernel it cannot factor."""
    return 2 if kernel.numel() <= MAX_CONST_TAPS else 0


def gaussian_blur(
    image, kernel, *, variant=DEFAULT_VARIANT, reg_outputs=REG_OUTPUTS, cluster_blocks=2
):
    """reg_outputs controls the direct tile, cluster_blocks the persistent strip."""
    if cluster_blocks not in (2, 4, 8):
        raise ValueError("cluster_blocks must be 2, 4 or 8")
    if variant != 7 and cluster_blocks != 2:
        raise ValueError("cluster_blocks applies only to cuda_sep_persistent")
    if variant not in range(len(VARIANT_NAMES)):
        raise ValueError(f"variant must be in 0..{len(VARIANT_NAMES) - 1}: {VARIANT_NAMES}")
    if reg_outputs not in REG_OUTPUT_CHOICES:
        raise ValueError(f"reg_outputs must be one of {REG_OUTPUT_CHOICES}")
    if reg_outputs != REG_OUTPUTS and variant != 2:
        raise ValueError("reg_outputs applies only to cuda_direct_tile")
    out = torch.empty_like(image, memory_format=torch.contiguous_format)
    if variant in SEPARABLE_VARIANTS:
        kh, kw = kernel.shape
        factors = api.separable_factors(kernel) if kh + kw <= MAX_CONST_TAPS else None
        if factors is not None:
            col, row = (f.to(image.device) for f in factors)
            extension().gaussian_blur_separable(image, row, col, out, variant, cluster_blocks)
            return out
        variant = direct_fallback(kernel)
    if variant in (1, 2) and kernel.numel() > MAX_CONST_TAPS:
        name = "cuda_" + VARIANT_NAMES[variant]
        raise ValueError(f"{name} holds at most {MAX_CONST_TAPS} kernel taps")
    extension().gaussian_blur(image, kernel, out, variant, reg_outputs)
    return out
