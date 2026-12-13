"""Triton Gaussian blur: 2-D output tiles with explicit block shapes, no hand-written windows.

Each program owns a BLOCK_H x BLOCK_W tile of outputs in FP32 accumulators and walks the
taps; per tap it loads one weight (the same address for every lane) and the whole shifted
input tile, masked to zero outside the image, then does one FMA per output. Reuse between
taps and between neighbouring programs is left to L1/L2 and to whatever the compiler does
with the loads; there is no shared-memory staging or register window. The comparison with
the CUDA variants asks how much of their ranking survives that.

variant "direct" (triton_direct): the full KH x KW loop, row-major, like cuda_direct.
variant "sep" (triton_sep, the default `triton`): two passes with the factors from
api.separable_factors, a KW-tap row pass into an FP32 intermediate in global memory, then
a KH-tap column pass, both on the same tiles; summed n then m like cuda_sep_2pass. A fused
version would need the row pass at KH vertical shifts of the tile, which without shared
memory is the direct filter's KH * KW FMAs again, so there is none. Kernels
separable_factors rejects run the direct kernel. The factorization is a host SVD that
synchronizes the stream on every call.

Tile shape and warp count are explicit arguments with no autotuning. The default 16 x 64
tile gives 8 outputs per thread at 4 warps, laid out by Triton along the contiguous
column axis.
"""

import torch
import triton
import triton.language as tl

from problems.gaussian_blur import api

IMPLEMENTED = True
VARIANTS = ("direct", "sep")
MAX_TILE = 8192  # outputs per program: 64 FP32 accumulators per thread at 4 warps


@triton.jit
def direct_kernel(
    image_ptr, kernel_ptr, out_ptr, h, w, kh, kw, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr
):
    rows = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    cols = tl.program_id(0).to(tl.int64) * BLOCK_W + tl.arange(0, BLOCK_W)
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for m in range(kh):
        r = rows + (m - kh // 2)
        r_in = (r >= 0) & (r < h)
        for n in range(kw):
            c = cols + (n - kw // 2)
            mask = r_in[:, None] & ((c >= 0) & (c < w))[None, :]
            x = tl.load(image_ptr + r[:, None] * w + c[None, :], mask=mask, other=0.0)
            weight = tl.load(kernel_ptr + m * kw + n).to(tl.float32)
            acc += x.to(tl.float32) * weight
    out_mask = (rows < h)[:, None] & (cols < w)[None, :]
    out_ptrs = out_ptr + rows[:, None] * w + cols[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=out_mask)


@triton.jit
def pass_kernel(
    src_ptr,
    taps_ptr,
    dst_ptr,
    h,
    w,
    k,
    ALONG_ROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """One 1-D pass of k FP32 taps: along each row (shifted columns) when ALONG_ROWS, else
    down each column (shifted rows). Sources outside the image read 0, which is both the
    image's zero padding and the intermediate's: its rows outside the image are all zero."""
    rows = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    cols = tl.program_id(0).to(tl.int64) * BLOCK_W + tl.arange(0, BLOCK_W)
    rows_in, cols_in = rows < h, cols < w
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for j in range(k):
        if ALONG_ROWS:
            c = cols + (j - k // 2)
            mask = rows_in[:, None] & ((c >= 0) & (c < w))[None, :]
            ptrs = src_ptr + rows[:, None] * w + c[None, :]
        else:
            r = rows + (j - k // 2)
            mask = ((r >= 0) & (r < h))[:, None] & cols_in[None, :]
            ptrs = src_ptr + r[:, None] * w + cols[None, :]
        x = tl.load(ptrs, mask=mask, other=0.0)
        acc += x.to(tl.float32) * tl.load(taps_ptr + j)
    dst_ptrs = dst_ptr + rows[:, None] * w + cols[None, :]
    tl.store(dst_ptrs, acc.to(dst_ptr.dtype.element_ty), mask=rows_in[:, None] & cols_in[None, :])


def _power_of_two(value):
    return isinstance(value, int) and value > 0 and not value & (value - 1)


def gaussian_blur(image, kernel, *, variant="sep", block_h=16, block_w=64, num_warps=4):
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if not (_power_of_two(block_h) and _power_of_two(block_w)):
        raise ValueError("block_h and block_w must be positive powers of two")
    if block_h * block_w > MAX_TILE:
        raise ValueError(f"block_h * block_w must be at most {MAX_TILE}")
    if num_warps not in (1, 2, 4, 8, 16, 32):
        raise ValueError("num_warps must be a supported power of two")
    (h, w), (kh, kw) = image.shape, kernel.shape
    grid = (triton.cdiv(w, block_w), triton.cdiv(h, block_h))
    if grid[1] > 65535:
        raise ValueError(f"at most {65535 * block_h} rows with block_h = {block_h}")
    out = torch.empty_like(image, memory_format=torch.contiguous_format)
    factors = api.separable_factors(kernel) if variant == "sep" else None
    shape = {"BLOCK_H": block_h, "BLOCK_W": block_w, "num_warps": num_warps}
    with torch.cuda.device(image.device):
        if factors is None:
            direct_kernel[grid](image, kernel, out, h, w, kh, kw, **shape)
        else:
            col, row = (f.to(image.device) for f in factors)
            inter = torch.empty((h, w), dtype=torch.float32, device=image.device)
            pass_kernel[grid](image, row, inter, h, w, kw, ALONG_ROWS=True, **shape)
            pass_kernel[grid](inter, col, out, h, w, kh, ALONG_ROWS=False, **shape)
    return out
